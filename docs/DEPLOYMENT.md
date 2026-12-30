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

### Option A: your own domain through a Cloudflare tunnel (chosen)

`vision.matin.cc`, step by step in [CLOUDFLARE_SETUP.md](CLOUDFLARE_SETUP.md). A real certificate, nothing to
install on the phone, works from any network. The site is on the internet, so the key link is the lock.
Camera pictures pass through Cloudflare, encrypted on both legs but decrypted in between.

### Option B: Tailscale

Only devices signed in to your own Tailscale network can open the address, and pictures stay between
your own devices. The phone needs the Tailscale app.

1. On the Spark: `tailscale serve --bg --https=8443 http://127.0.0.1:8090`
2. On the iPhone and the Mac: install the Tailscale app and sign in to the same network.
3. In `.env`: `ARVL_PUBLIC_URL=https://<name-of-the-spark>.<your-tailnet>.ts.net:8443`. Then open what
   `scripts/lab.sh link` prints.

To undo it: `tailscale serve --https=8443 off`. Use `serve`, never `funnel`: `funnel` is public.

### Not recommended: a self-made certificate

The page opens after a warning, but iPhone Safari is reported to refuse the live connection (WebSocket)
with such a certificate: [1](https://gist.github.com/apankrat/612dde3d7f01c4713c9579b0a94d9547),
[2](https://cockpit-project.org/running/safari). Not tried here. `ARVL_TLS_CERT` and `ARVL_TLS_KEY` exist
for a certificate the phone really trusts.

## On the iPhone

1. Open the key link (`scripts/lab.sh link`) in Safari, press **Start camera**, allow the camera.
   For somebody else's phone: **Connect phone** in the dashboard, and let them scan the code.
2. Type what to find, for example `cup, bottle`, or tap an object.
3. Tap an outlined object to see its name and state. **Remember** stores it right away.
4. Optional: in Safari, Share, **Add to Home Screen** opens it without the address bar.

If the camera was refused once: page menu next to the address, Website Settings, Camera, Allow.
The screen stays on while the camera runs. After the phone was locked, the camera and the
connection come back by themselves.

## Security

- The key link signs a device in for 30 days, with full access. Whoever has the link can use the lab.
  New key: `scripts/lab.sh stop`, delete `data/access_token.txt` and `data/signing_key.txt`, start again.
- A phone connected by scanning a code can do less: the code works once, for 5 minutes, and opens one
  session. That phone cannot see other sessions, memory, clips or settings.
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
