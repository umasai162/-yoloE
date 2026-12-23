"""Single tyre wash polygon editor."""
from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
from PIL import Image
import streamlit as st

def _encode_frame_to_data_url(frame_rgb: np.ndarray, max_width: int = 960) -> str:
    """Encode an RGB frame to a JPEG data URL for fast browser rendering."""
    img = Image.fromarray(frame_rgb)
    if img.width > max_width:
        scale = max_width / img.width
        img = img.resize((max_width, max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"




_POLYGON_JS = """
export default function({parentElement, data, setStateValue}) {
  const canvas = parentElement.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const img = parentElement.querySelector('img');
  const [undo, clear] = parentElement.querySelectorAll('button');
  img.src = data.image;
  const points = canvas.points ??= data.points.slice();
  function draw() {
    const {width:w, height:h} = canvas;
    ctx.clearRect(0,0,w,h);
    undo.disabled = clear.disabled = !points.length;
    if (!points.length) return;
    ctx.beginPath();
    for (const [x,y] of points) ctx.lineTo(x*w,y*h);
    if (points.length >= 3) ctx.closePath();
    ctx.fillStyle = data.color + '33';
    ctx.fill();
    ctx.strokeStyle = data.color;
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = 'white';
    for (const [x,y] of points) {
      ctx.beginPath();
      ctx.arc(x*w,y*h,5,0,2*Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  }
  function publish() {
    draw();
    setStateValue('points',points.slice());
  }
  canvas.onclick = e => {
    const r = canvas.getBoundingClientRect();
    const x = (e.clientX-r.left)/r.width, y = (e.clientY-r.top)/r.height;
    if (points.some(([a,b])=>Math.hypot((a-x)*r.width,(b-y)*r.height)<5)) return;
    points.push([x,y]);
    publish();
  };
  undo.onclick = () => { points.pop(); publish(); };
  clear.onclick = () => { points.length=0; publish(); };
  draw();
}
"""
_EDITOR = st.components.v2.component(
    "tyre_wash_polygon",
    html="""<div style="position:relative">
    <img draggable="false" alt="Wash area preview" style="width:100%;display:block">
    <canvas width="1200" height="800" style="position:absolute;inset:0;width:100%;height:100%;cursor:crosshair"></canvas>
    </div><button type="button">Undo point</button> <button type="button">Clear polygon</button>""",
    js=_POLYGON_JS,
)


def render_roi_editor(frame_rgb: np.ndarray, key: str, color: str = "#22ea82") -> list[list[float]]:
    current = getattr(st.session_state.get(key), "points", None) or []
    result = _EDITOR(data={"image": _encode_frame_to_data_url(frame_rgb), "points": current, "color": color},
                     key=key, default={"points": []}, on_points_change=lambda: None)
    return result.points or []
