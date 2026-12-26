const API = "http://127.0.0.1:8000";
const $ = (id) => document.getElementById(id);
let cameraStream = null;
let cameraTimer = null;
let cameraBusy = false;

async function apiHealth() {
  try {
    const response = await fetch(API + "/health");
    const data = await response.json();
    const el = $("serviceStatus");
    if (response.ok && data.status === "ok") {
      el.textContent = `API ready · ${data.device} · ${data.gallery_people} enrolled`;
      el.classList.remove("bad");
      await refreshGallery();
    } else {
      el.textContent = data.model_error || "API is running but model is not ready.";
      el.classList.add("bad");
    }
  } catch {
    $("serviceStatus").textContent = "API not running. Start FastAPI on port 8000.";
    $("serviceStatus").classList.add("bad");
  }
}

async function refreshGallery() {
  try {
    const r = await fetch(API + "/gallery");
    if (r.ok) {
      const data = await r.json();
      $("galleryNames").textContent = data.people.length ? data.people.join(", ") : "No one enrolled yet";
    }
  } catch { $("galleryNames").textContent = "API unavailable"; }
}
function showError(target, error) {
  $(target).textContent = error?.message || String(error);
}
async function postFile(path, file, extra = {}) {
  const body = new FormData();
  body.append("file", file);
  Object.entries(extra).forEach(([key, value]) => body.append(key, value));
  const response = await fetch(API + path, { method: "POST", body });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

// Tabs
document.querySelectorAll(".tab").forEach((button) => button.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === button));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("hidden", p.id !== button.dataset.panel));
}));

// Enrollment: each selected image is posted separately to the local backend.
$("enrollForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const name = $("personName").value.trim();
  const files = [...$("enrollFiles").files];
  if (!name || !files.length) return;
  $("enrollMessage").textContent = "Enrolling…";
  let completed = 0;
  try {
    for (const file of files) {
      await postFile("/enroll", file, { name });
      completed++;
    }
    $("enrollMessage").textContent = `Enrolled ${completed} photo(s) for ${name}.`;
    $("enrollFiles").value = "";
    await refreshGallery();
  } catch (error) {
    $("enrollMessage").textContent = `Enrolled ${completed} photo(s); stopped: ${error.message}`;
  }
});

// Single image recognition with canvas boxes.
$("imageFile").addEventListener("change", () => {
  const file = $("imageFile").files[0];
  $("recognizeImage").disabled = !file;
  $("imageResult").textContent = file ? "Ready to recognize." : "Select an image to begin.";
  if (!file) {
    $("imagePreview").removeAttribute("src");
    document.querySelector(".preview-wrap").style.display = "none";
    return;
  }
  $("imagePreview").src = URL.createObjectURL(file);
  document.querySelector(".preview-wrap").style.display = "block";
});
$("imagePreview").addEventListener("load", () => {
  const img = $("imagePreview"), canvas = $("imageOverlay");
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
});
$("recognizeImage").addEventListener("click", async () => {
  const file = $("imageFile").files[0];
  $("recognizeImage").disabled = true;
  $("imageResult").textContent = "Processing image…";
  try {
    const data = await postFile("/recognize", file);
    $("imageResult").textContent = JSON.stringify(data, null, 2);
    const canvas = $("imageOverlay"), ctx = canvas.getContext("2d");
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.lineWidth = Math.max(2,canvas.width/300); ctx.font = `bold ${Math.max(14,canvas.width/40)}px sans-serif`;
    data.results.forEach((item) => {
      const [x,y,w,h] = item.box;
      ctx.strokeStyle = item.matched ? "#22d3a7" : "#ff7b62";
      ctx.strokeRect(x,y,w,h);
      const label = item.name + (item.score == null ? "" : ` · ${item.score.toFixed(3)}`);
      const fontSize = Math.max(14,canvas.width/40);
      ctx.font = `bold ${fontSize}px sans-serif`;
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillRect(x,Math.max(0,y-fontSize-8),ctx.measureText(label).width+10,fontSize+8);
      ctx.fillStyle = "#10201e"; ctx.fillText(label,x+5,Math.max(fontSize,y-6));
    });
  } catch (error) { showError("imageResult",error); }
  finally { $("recognizeImage").disabled = false; }
});

// Video recognition samples frames on the backend.
$("videoFile").addEventListener("change", () => {
  $("recognizeVideo").disabled = !$("videoFile").files.length;
  $("videoResult").textContent = "Ready to analyze.";
});
$("recognizeVideo").addEventListener("click", async () => {
  $("recognizeVideo").disabled = true; $("videoResult").textContent = "Analyzing sampled frames…";
  try {
    const data = await postFile("/recognize/video",$("videoFile").files[0]);
    $("videoResult").textContent = JSON.stringify(data,null,2);
  } catch (error) { showError("videoResult",error); }
  finally { $("recognizeVideo").disabled = false; }
});

// Webcam captures a still every selected interval and sends it only to localhost.
$("startCamera").addEventListener("click", async () => {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({video:{facingMode:"user"},audio:false});
    $("cameraVideo").srcObject = cameraStream;
    $("startCamera").disabled = true; $("stopCamera").disabled = false;
    scheduleCamera();
  } catch (error) { showError("cameraResult",new Error("Camera unavailable or permission denied: " + error.message)); }
});
function scheduleCamera() {
  clearInterval(cameraTimer);
  cameraTimer = setInterval(captureCamera, Number($("cameraInterval").value)*1000);
}
async function captureCamera() {
  if (cameraBusy || !cameraStream || $("cameraVideo").readyState < 2) return;
  cameraBusy = true;
  try {
    const video = $("cameraVideo"), canvas = $("cameraCanvas");
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    const overlay = $("cameraOverlay");
    overlay.width = canvas.width; overlay.height = canvas.height;
    canvas.getContext("2d").drawImage(video,0,0);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve,"image/jpeg",0.85));
    const data = await postFile("/recognize",new File([blob],"webcam.jpg",{type:"image/jpeg"}));
    $("cameraResult").textContent = JSON.stringify(data,null,2);
    const overlay = $("cameraOverlay"), ctx = overlay.getContext("2d");
    ctx.clearRect(0,0,overlay.width,overlay.height);
    ctx.lineWidth = Math.max(2,overlay.width/300);
    ctx.font = `bold ${Math.max(14,overlay.width/40)}px sans-serif`;
    for (const item of data.results) {
      const [x,y,w,h] = item.box;
      ctx.strokeStyle = item.matched ? "#22d3a7" : "#ff7b62";
      ctx.strokeRect(x,y,w,h);
      const label = item.name + (item.score == null ? "" : ` · ${item.score.toFixed(3)}`);
      const size = Math.max(14,overlay.width/40);
      ctx.font = `bold ${size}px sans-serif`;
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fillRect(x,Math.max(0,y-size-8),ctx.measureText(label).width+10,size+8);
      ctx.fillStyle = "#10201e"; ctx.fillText(label,x+5,Math.max(size,y-6));
    }
  } catch (error) { showError("cameraResult",error); }
  finally { cameraBusy = false; }
}
$("cameraInterval").addEventListener("change",scheduleCamera);
$("stopCamera").addEventListener("click",() => {
  clearInterval(cameraTimer);
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null; $("cameraVideo").srcObject = null;
  const overlay = $("cameraOverlay");
  overlay.getContext("2d").clearRect(0,0,overlay.width,overlay.height);
  $("startCamera").disabled = false; $("stopCamera").disabled = true;
  $("cameraResult").textContent = "Webcam stopped.";
});

apiHealth();
