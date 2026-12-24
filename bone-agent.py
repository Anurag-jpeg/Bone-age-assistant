import cv2
import gradio as gr
import matplotlib
import numpy as np
import ollama
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF

LLM = "qwen3.5:4b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class BoneNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = timm.create_model("resnet50" , pretrained = False , num_classes=0)
        self.sex = nn.Sequential(nn.Linear(1,32),nn.ReLU())
        self.head = nn.Sequential( nn.Linear(self.cnn.num_features + 32 , 256),nn.ReLU() ,
                                  nn.Dropout(0.2),nn.Linear(256,1))

    def forward(self,x,sex):
        return self.head(torch.cat([self.cnn(x), self.sex(sex)], 1)).squeeze(1)

ckpt = torch.load("best.pt",map_location=DEVICE , weights_only=False)
ckpt.setdefault("threshold", 3.5447)
model = BoneNet().to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

gate = timm.create_model("resnet18", num_classes=2)
gate.load_state_dict(torch.load("gate.pt", map_location=DEVICE))
gate.to(DEVICE).eval()
gate_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def load_xray(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return Image.fromarray(g).convert("RGB")

def pad_square(img):
    w, h = img.size
    s = max(w, h)
    return TF.pad(img, [(s-w)//2, (s-h)//2, s-w-(s-w)//2, s-h-(s-h)//2])

tfm = T.Compose([T.Lambda(pad_square), T.Resize((512, 512)), T.ToTensor(),
                 T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def analyze(path,male):
    x = tfm(load_xray(path))
    xb = x[None].to(DEVICE)
    sb = torch.tensor([[float(male)]], device=DEVICE)

    with torch.no_grad():
        p = torch.stack([model(TF.rotate(xb, a), sb) for a in [-5, 0, 5]]).cpu()
    age = float(p.mean()) * float(ckpt["std"]) + float(ckpt["mean"])
    spread = float(p.std()) * float(ckpt["std"])

    store = {}
    hook = model.cnn.layer4.register_forward_hook(lambda m, i, o: store.update(a=o))
    out = model(xb, sb)
    hook.remove()
    grad = torch.autograd.grad(out.sum(), store["a"])[0]
    cam = (grad.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True).abs()
    cam = F.interpolate(cam, x.shape[1:], mode="bilinear")[0, 0].detach().cpu().numpy()
    cam /= cam.max() + 1e-8
    base = np.array(T.Resize((512, 512))(pad_square(load_xray(path)))) / 255
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = (255 * (0.65 * base + 0.35 * heat)).astype(np.uint8)

    result = {"bone_age_months": round(age, 1),
              "spread_months": round(spread, 2),
              "needs_review": bool(spread > ckpt["threshold"])}
    return result, overlay



def run_agent(path, sex):
    if path is None or sex is None:
        return "Please upload an X-ray and choose the sex.", None
    state = {}

    # Reject images that are clearly not X-rays (e.g., colour photos).
    rgb = np.array(Image.open(path).convert("RGB")).astype(int)
    coloured = (rgb.max(axis=2) - rgb.min(axis=2)) > 20
    if coloured.mean() > 0.02:
        return "Rejected: this looks like a colour photo, not an X-ray.", None

    # classifier check 
    g = gate_tf(Image.open(path).convert("L").convert("RGB"))[None].to(DEVICE)
    with torch.no_grad():
        if gate(g).softmax(1)[0, 1] < 0.5:
            return "Rejected: this does not look like a hand X-ray.", None

    # The tools take no arguments, so the LLM cannot alter the path or sex.
    def analyze_xray():
        """Estimate bone age. Use only if the image is a clear hand X-ray."""
        state["result"], state["overlay"] = analyze(path, sex == "Male")
        return str(state["result"])

    def reject_image():
        """Use if the image is not a usable hand X-ray."""
        state["rejected"] = True
        return "Image rejected."

    tools = {"analyze_xray": analyze_xray, "reject_image": reject_image}
    messages = [{
        "role": "user",
        "content": "You are screening X-rays. Call analyze_xray only if this shows "
           "one hand and wrist with all five fingers extended and clearly "
           "visible. If fingers are missing, folded, overlapping or deformed, "
           "or the image is faint or not a hand X-ray, call reject_image.",
        "images": [path],
    }]

    reply = ollama.chat(model=LLM, messages=messages,
                        tools=list(tools.values()), think=False).message
    if not reply.tool_calls:
        return "The agent could not decide. Please review this image manually.", None

    name = reply.tool_calls[0].function.name
    if name not in tools:
        return "The agent chose an unknown action. Please try again.", None
    output = tools[name]()
    if state.get("rejected"):
        return "Rejected: please upload a clear hand X-ray.", None

    # Check that the model's prediction is plausible (0-19 years).
    if not 0 <= state["result"]["bone_age_months"] <= 228:
        return ("Rejected: the model gave an implausible result. "
            "Check that this is a hand X-ray."), None

    r = state["result"]
    status = ("The prediction changed noticeably when the image was rotated, "
              "so a person should review it."
              if r["needs_review"] else
              "The prediction was fairly stable when the image was rotated, "
              "but it can still be wrong.")
    prompt = ("Rewrite these facts in 2 simple sentences. Add nothing else.\n"
              f"A computer model estimated a bone age of {r['bone_age_months']} months. "
              f"{status}")
    summary = ollama.chat(model=LLM, think=False,
                          messages=[{"role": "user", "content": prompt}]).message.content

    # Key facts are written by code, not by the LLM.
    r = state["result"]
    report = (f"Estimated bone age: {r['bone_age_months']} months\n"
              f"Spread: {r['spread_months']} months\n"
              f"{'NEEDS HUMAN REVIEW' if r['needs_review'] else 'No instability flag'}\n\n"
              f"{summary}\n\nEducational use only. Not a medical diagnosis.")
    return report, state["overlay"]


gr.Interface(
    fn=run_agent,
    inputs=[gr.Image(type="filepath", label="Hand X-ray"),
            gr.Radio(["Female", "Male"], label="Sex")],
    outputs=[gr.Textbox(label="Report", lines=10), gr.Image(label="Grad-CAM")],
    title="Bone Age Assistant",
).launch()