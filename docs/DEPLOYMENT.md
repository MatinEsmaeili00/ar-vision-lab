# Install, start, and connect the iPhone

## First time on a DGX Spark

Needs Docker with the NVIDIA runtime (already on DGX OS) and a SAM 3 checkpoint. Access to SAM 3 is
granted by Meta on [Hugging Face](https://huggingface.co/facebook/sam3). If `sam3.pt` is already in
`~/.cache/huggingface`, it is found by itself.

```bash
git clone https://github.com/MatinEsmaeili00/ar-vision-lab && cd ar-vision-lab
cp .env.example .env             # optional, the defaults work
scripts/setup.sh                 # builds the image, converts SAM 3, downloads the other models (7 GB, 10 GB on disk)
scripts/lab.sh start
scripts/lab.sh token             # the password for the dashboard
```

| Command | What it does |
|---|---|
| `scripts/lab.sh start` / `stop` / `restart` | the `ar-vision-lab` containers only |
| `scripts/lab.sh rebuild` | build again after a code change, then start |
| `scripts/lab.sh logs` | follow the log |
| `scripts/lab.sh status` | is it running, is SAM 3 loaded |
| `scripts/lab.sh test` | backend tests |
| `tests/e2e/run.sh` | browser test with the real model, on a separate copy with empty data |

After a start it takes about half a minute until SAM 3 is compiled. The dashboard shows
"SAM 3 is loading" until then.

## Why the iPhone needs https

Safari only gives a web page the camera on a secure address. `http://192.168...` does not work.
The app listens on the Spark only (`127.0.0.1:8090`), so one of these has to stand in front.

### Option A: Tailscale (recommended)

Private: only devices signed in to your own Tailscale network can open the address. The certificate
is real, so nothing has to be installed or trusted on the phone.

1. On the Spark: `tailscale serve --bg --https=8443 http://127.0.0.1:8090`
2. On the iPhone and the Mac: install the Tailscale app and sign in to the same network.
3. On the Mac open `https://<name-of-the-spark>.<your-tailnet>.ts.net:8443`.
4. Press **Connect phone** and scan the code with the iPhone camera.

To undo it: `tailscale serve --https=8443 off`. Use `serve`, never `funnel`: `funnel` is public.

### Option B: your own domain through Cloudflare Tunnel

For example `vision.matin.cc`. **Not set up. It changes DNS and a tunnel, so it needs your decision.**

1. Add a public hostname to a tunnel that runs on the Spark, service `http://127.0.0.1:8090`.
2. Put Cloudflare Access in front of it (only your e-mail address), because it is then on the internet.
3. In `.env`: `ARVL_ALLOWED_ORIGINS=https://vision.matin.cc`, then `scripts/lab.sh start`.

Camera pictures then pass through Cloudflare's network, encrypted on both legs but decrypted in
between. With option A they stay between your own devices.

### Option C: your own certificate on the local network

Set `ARVL_TLS_CERT` and `ARVL_TLS_KEY`, for example with [mkcert](https://github.com/FiloSottile/mkcert),
and trust its root certificate on the phone. More work, and useless on networks that block devices
from seeing each other.

## On the iPhone

1. Scan the code, allow the camera, press **Start camera**.
2. Type what to find, for example `cup, bottle`, or tap an object.
3. Tap an outlined object to see its name and state. **Remember** stores it right away.
4. Optional: in Safari, Share, **Add to Home Screen** opens it without the address bar.

If the camera was refused once: page menu next to the address, Website Settings, Camera, Allow.
The screen stays on while the camera runs. After the phone was locked, the camera and the
connection come back by themselves.

## Security

- The dashboard needs the access token. Phones get a one-time code, valid for 5 minutes, that opens
  exactly one session. A phone cannot see other sessions, memory, clips or settings.
- Cookies are signed, `HttpOnly` and `SameSite=Strict`. Other websites cannot use the API or the
  sockets. Sign-in, pairing and uploads are rate limited.
- Nothing is recorded unless you press **Record**, and then the phone shows "Recording".
- Object memory does keep small pictures of remembered objects. **Forget** deletes them. Turn
  "Remember new objects by itself" off if you do not want that.
- No picture leaves the Spark. The models run locally and offline (`HF_HUB_OFFLINE=1`).

## Data

| What | Where |
|---|---|
| Object memory | `data/memory.sqlite` |
| Recordings and uploads | `data/clips/` |
| Your own experiments | `data/experiments/` |
| Models | `models/` |

To keep recordings on the NAS, set `ARVL_HOST_DATA` in `.env` to a folder on it. SQLite on a network
share can be slow or lock up, so a local folder with a regular copy is safer.

## When something is wrong

| You see | Do this |
|---|---|
| "Safari only allows the camera on a secure address" | open the https address, not http or an IP |
| "SAM 3 did not load" | `scripts/lab.sh logs`; usually `models/sam3-video-hf` is missing: `scripts/setup.sh` |
| Very slow results | look at **Performance**: another program may be using the GPU |
| "MOCK, not real AI" | `ARVL_SEGMENTER=sam3` in `.env`, then start again |
| Port 8090 is taken | `ARVL_HOST_PORT` in `.env` |
