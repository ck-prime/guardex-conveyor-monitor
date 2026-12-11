const $ = id => document.getElementById(id);
let config, session, socket, history = [], snapshot, reference, loaded = false;
let refresh;
let lastPlaybackFrame = -1;
const terminal = ["COMPLETED", "FAILED", "STOPPED"];
const ids = ["count","belt","belt-state","active","fps","source-fps","latency","unit"];
const fixed = (number, digits = 1) => number == null ? "—" : number.toFixed(digits);
const base = () => "/api/sessions/" + session;

async function request(url, method = "GET", data) {
  const form = data instanceof FormData;
  const response = await fetch(url, {method, headers: data && !form ? {"Content-Type":"application/json"} : {},
    body: data ? (form ? data : JSON.stringify(data)) : undefined});
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    const detail = problem.detail;
    throw Error(Array.isArray(detail) ? detail.map(item => item.msg).join("; ") : detail || response.statusText);
  }
  return response.json();
}

function handle(action) {
  return async () => {
    $("error").textContent = "";
    try { await action(); } catch (error) { $("error").textContent = error.message; }
  };
}

function drawMetrics(m) {
  const empty = () => ids.forEach(id => $(id).textContent = "—");
  $("objects").replaceChildren();
  if (!m) { empty(); return; }
  $("count").textContent = m.total_count;
  $("active").textContent = m.active_count;
  $("belt").textContent = m.belt.speed == null ? "Unavailable" : fixed(m.belt.speed)+" "+m.belt.unit;
  $("belt-state").textContent = m.belt.state + " · " + m.belt.valid_features + " features";
  $("fps").textContent = fixed(m.performance.processing_fps);
  $("source-fps").textContent = fixed(m.performance.source_fps);
  $("latency").textContent = fixed(m.performance.latency_ms) + " ms";
  $("unit").textContent = m.calibration.is_calibrated ? "Belt plane (cm/s)" : "Processing image (px/s)";
  for (const obj of m.objects) {
    const row = $("objects").insertRow();
    for (const value of [obj.track_id, obj.label, obj.speed == null ? "—" : fixed(obj.speed)+" "+obj.unit,
      fixed(100*obj.confidence, 0)+"%", obj.counted ? "Yes" : "No"]) row.insertCell().textContent = value;
  }
}

function clearMedia() {
  history = []; loaded = false;
  lastPlaybackFrame = -1;
  $("player").pause(); $("player").removeAttribute("src"); $("player").load(); $("player").hidden = true;
  $("live").removeAttribute("src"); $("live").hidden = true;
  $("empty").hidden = false;
  $("downloads").replaceChildren();
  drawMetrics(null);
}

function playback() {
  if ($("player").hidden) return;
  const t = $("player").currentTime + .00005;
  if (!history.length) {
    const frame = Math.floor(t * (snapshot?.summary?.playback_fps || 24));
    if (frame === lastPlaybackFrame) return;
    lastPlaybackFrame = frame;
    const origin = base();
    request(origin+"/metrics?at="+t).then(metrics => {
      if (origin === base() && frame === lastPlaybackFrame) drawMetrics(metrics);
    }).catch(error => $("error").textContent = error.message);
    return;
  }
  let lo = 0, hi = history.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (history[mid].playback_timestamp <= t) lo = mid+1; else hi = mid;
  }
  drawMetrics(history[Math.max(0, lo-1)]);
}

async function display(state) {
  if (state.session_id !== session) return;
  snapshot = state;
  $("status").textContent = state.status;
  $("error").textContent = state.error || "";
  $("progress").value = state.metrics?.progress || 0;
  const active = ["RUNNING","PROCESSING","PAUSED","STOPPING"].includes(state.status);
  $("start").disabled = active;
  $("pause").disabled = !["RUNNING","PROCESSING"].includes(state.status);
  $("resume").disabled = state.status !== "PAUSED";
  $("stop").disabled = !["RUNNING","PROCESSING","PAUSED","READY"].includes(state.status);
  $("reset").disabled = !terminal.includes(state.status);
  if (!loaded) drawMetrics(state.metrics);
  if (terminal.includes(state.status)) {
    clearInterval(refresh);
    if (state.summary && !loaded) {
      loaded = true;
      const origin = base();
      if (state.summary.frames < 5000) {
        const response = await fetch(origin+"/download/metrics.json");
        if (response.ok && session === state.session_id) history = await response.json();
      }
      if (session !== state.session_id) return;
      for (const [file, title] of [["frame_metrics.csv","Frame CSV"], ["counting_events.csv","Events CSV"],
        ["metrics.json","Metrics JSON"], ["summary.json","Summary JSON"]]) addLink(file,title);
      const video = await fetch(origin+"/video", {headers:{Range:"bytes=0-0"}});
      await video.body?.cancel();
      if (video.ok && session === state.session_id) {
        $("live").hidden = true; $("live").removeAttribute("src"); $("empty").hidden = true;
        $("player").hidden = false; $("player").src = origin+"/video"; addLink("annotated.mp4","Annotated MP4");
        playback();
      }
    }
  }
}

function addLink(file, title) {
  const link = document.createElement("a");
  link.textContent = title; link.href = base()+"/download/"+file;
  $("downloads").append(link);
}

function watch() {
  socket?.close();
  clearInterval(refresh);
  const id = session;
  socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://")+location.host+"/ws/sessions/"+id);
  socket.onmessage = event => display(JSON.parse(event.data)).catch(error => $("error").textContent = error.message);
  socket.onclose = () => {
    if (session !== id || terminal.includes(snapshot?.status)) return;
    refresh = setInterval(async () => {
      if (session === id) await handle(async () => display(await request(base())))();
    }, 350);
  };
}

function readForm() {
  return {...config, mode:$("detector").value, confidence:Number($("confidence").value),
    image_size:Number($("image-size").value), direction:$("direction").value, debug:$("debug").checked,
    length_cm:$("length").value ? Number($("length").value) : null,
    width_cm:$("width").value ? Number($("width").value) : null};
}

function renderConfig(value) {
  config = value;
  for (const [id,key] of [["detector","mode"],["confidence","confidence"],["image-size","image_size"],
    ["direction","direction"],["length","length_cm"],["width","width_cm"]]) $(id).value = config[key] ?? "";
  $("debug").checked = config.debug;
  drawCanvas();
}

function drawCanvas() {
  if (!reference) return;
  const canvas = $("canvas"), ctx = canvas.getContext("2d");
  ctx.drawImage(reference, 0, 0, canvas.width, canvas.height);
  const colors = {roi:"#40ddaa", belt_roi:"#34aaff", line:"#ffdb46", calibration_points:"#ff7eed"};
  for (const [name,color] of Object.entries(colors)) {
    const points = config[name] || [];
    ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = 3; ctx.beginPath();
    points.forEach(([x,y], i) => {
      x *= canvas.width; y *= canvas.height;
      if (i) ctx.lineTo(x,y); else ctx.moveTo(x,y);
    });
    if (points.length > 2) ctx.closePath();
    ctx.stroke();
    points.forEach(([x,y], i) => {
      ctx.fillRect(x*canvas.width-4,y*canvas.height-4,8,8);
      if (name === "calibration_points") ctx.fillText(String(i+1),x*canvas.width+6,y*canvas.height-6);
    });
  }
}

async function loadProfile() {
  reference = null; $("canvas").hidden = true;
  const profile = $("video-id").selectedOptions[0]?.dataset.profile || "default";
  renderConfig(await request("/api/config?profile="+encodeURIComponent(profile)));
}

function addVideo(video, selected = false) {
  const option = new Option(video.filename,video.video_id,selected,selected);
  option.dataset.profile = video.profile;
  $("video-id").add(option);
}

$("video-id").onchange = handle(loadProfile);
$("kind").onchange = handle(async () => {
  $("camera-label").hidden = $("kind").value !== "webcam";
  $("url-label").hidden = $("kind").value !== "rtsp";
  if (["webcam","rtsp"].includes($("kind").value)) renderConfig(await request("/api/config"));
  else await loadProfile();
});
$("upload").onclick = handle(async () => {
  const file = $("file").files[0];
  if (!file) throw Error("Choose a video file first");
  const form = new FormData(); form.append("file",file);
  $("status").textContent = "Uploading";
  const video = await request("/api/videos/upload","POST",form);
  addVideo(video,true);
  await loadProfile(); $("status").textContent = "Ready";
});
$("start").onclick = handle(async () => {
  clearMedia();
  const kind = $("kind").value;
  if (!session || snapshot?.status !== "READY") {
    session = (await request("/api/sessions","POST",{kind,video_id:$("video-id").value || null,
      camera:Number($("camera").value),url:$("url").value || null,record:$("record").checked,config:readForm()})).session_id;
  }
  const state = await request(base()+"/start","POST");
  if (state.status === "RUNNING") { $("live").src = base()+"/stream"; $("live").hidden = false; $("empty").hidden = true; }
  await display(state); watch();
});
for (const action of ["pause","resume","stop","reset"]) $(action).onclick = handle(async () => {
  const result = await request(base()+"/"+action,"POST");
  if (action === "reset") { clearMedia(); session = result.session_id; }
  await display(result);
});
$("save").onclick = handle(async () => {
  renderConfig(await request("/api/config","PUT",readForm()));
  $("status").textContent = "Default configuration saved";
});
$("reference").onclick = handle(async () => {
  const image = new Image();
  if (!$("player").hidden && $("player").videoWidth) {
    $("player").pause();
    const grab = document.createElement("canvas");
    [grab.width,grab.height] = [$("player").videoWidth,$("player").videoHeight];
    grab.getContext("2d").drawImage($("player"),0,0);
    image.src = grab.toDataURL();
  } else if (!$("live").hidden && $("live").naturalWidth) {
    const grab = document.createElement("canvas");
    [grab.width,grab.height] = [$("live").naturalWidth,$("live").naturalHeight];
    grab.getContext("2d").drawImage($("live"),0,0);
    image.src = grab.toDataURL();
  } else image.src = "/api/videos/"+encodeURIComponent($("video-id").value)+"/preview";
  await image.decode();
  reference = image;
  const canvas = $("canvas"); canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
  canvas.hidden = false; drawCanvas();
});
$("canvas").onclick = event => {
  const rect = $("canvas").getBoundingClientRect(), key = $("edit").value;
  const points = [...(config[key] || [])], max = key === "line" ? 2 : key === "calibration_points" ? 4 : 32;
  if (points.length === max) points.length = 0;
  points.push([(event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height]);
  config[key] = points; drawCanvas();
};
$("clear").onclick = () => {
  const key = $("edit").value; config[key] = ["roi","line"].includes(key) ? [] : null;
  if (key === "calibration_points") $("length").value = $("width").value = "";
  drawCanvas();
};
$("player").ontimeupdate = $("player").onseeking = playback;
handle(async () => {
  for (const video of await request("/api/videos")) {
    addVideo(video);
  }
  await loadProfile();
})();
