# Put the lab on vision.matin.cc

**This page is a handover for the Claude on Matin's Mac.** The Spark side is finished and tested. What is
missing is one new Cloudflare tunnel, and its token on the Spark. Matin asked for this on 2026-12-30.

```
iPhone / Mac --https--> Cloudflare (vision.matin.cc) --tunnel--> "tunnel" container --> "lab" container :8090
                                                      both containers run on the Spark
```

The tunnel program runs **on the Spark**, not on the Mac. It calls Cloudflare from the inside, so no
port, router or firewall changes are needed. The Mac is only used to create the tunnel.

## Rules

- Make a **new** tunnel called `ar-vision-lab`. Do not change or delete existing tunnels, DNS records,
  firewall rules or other settings of `matin.cc`. The main site runs on Vercel and must stay as it is.
- The only DNS record to add is `vision`. It did not exist on 2026-12-30. If it exists now, stop and ask Matin.
- The tunnel token and the key link are secrets. Never put them in git, an issue, a log or a chat.
- If something needs a change for the whole domain, ask Matin first.

## 1. Create the tunnel (on the Mac)

First look: `dig +short vision.matin.cc` should print nothing.

**With the command line**

```bash
brew install cloudflared
ls ~/.cloudflared/cert.pem              # already there? Then skip the login. Do not replace it.
cloudflared tunnel login                # opens the browser: Matin picks matin.cc and clicks Authorize
cloudflared tunnel list                 # look at what exists, change nothing
cloudflared tunnel create ar-vision-lab
cloudflared tunnel route dns ar-vision-lab vision.matin.cc     # never with --overwrite-dns
```

Read the answer of the last command. It must say `vision.matin.cc`. If it says something like
`vision.matin.cc.other-domain.com`, the login belongs to another domain: tell Matin.

**Or in the browser**: Cloudflare dashboard, Zero Trust, Networks, Tunnels, **Create a tunnel**, type
Cloudflared, name `ar-vision-lab`. Skip the install step, but copy the token from it (one long word that
starts with `eyJ`). Then add a public hostname:

| Field | Value |
|---|---|
| Subdomain / domain | `vision` / `matin.cc` |
| Path | empty |
| Service | `HTTP`, `lab:8090` |

`lab` is the name of the app inside the Spark's Docker network. `localhost` would not work there.

## 2. Give the token to the Spark

From the Mac, without showing it (`SPARK` is what you normally use for `ssh`, for example `xrstudio@<spark>`):

```bash
cloudflared tunnel token ar-vision-lab | ssh SPARK '~/AR_ComputerVission/ar-vision-lab/scripts/lab.sh website token'
```

No ssh from the Mac? Then Matin runs this in a terminal on the Spark and pastes the token. It stays invisible:

```bash
cd ~/AR_ComputerVission/ar-vision-lab && scripts/lab.sh website token
```

It is stored in `.env` on the Spark, which git ignores.

## 3. Switch it on (on the Spark)

```bash
scripts/lab.sh website on
scripts/lab.sh website logs       # good: four lines with "Registered tunnel connection". Ctrl+C to leave
```

## 4. Check

```bash
curl -s https://vision.matin.cc/api/health                                      # "ready":true
curl -s -o /dev/null -w '%{http_code}\n' https://vision.matin.cc/api/sessions   # 401: strangers stay out
```

Then on the Spark: `scripts/lab.sh link`. It prints one address with a key in it. Matin opens it

- on the **iPhone, in Safari**: the camera page opens. Press **Start camera**, allow it, type `cup`.
- on the **Mac**: the dashboard opens and shows what the phone sees.

There is no password to type. Each device stays signed in for 30 days, after that `vision.matin.cc` is enough.
Send the link with AirDrop or iMessage to yourself; whoever has it can use the lab.

## When it does not work

| You see | Reason |
|---|---|
| Error 1033 | the tunnel is not running: `scripts/lab.sh website on`, then the logs |
| Error 502 | the service is wrong: it must be `http://lab:8090`; or the lab is not running: `scripts/lab.sh start` |
| 404 or 503 from the tunnel | the tunnel has no hostname rule: add the public hostname as in the table above |
| Page opens, phone says "reconnecting" | WebSockets are off: Cloudflare, `matin.cc`, Network, WebSockets. This is for the whole domain, so ask Matin |
| Page stays empty | Rocket Loader changes the page. Turn it off for `vision.matin.cc` only, with a Configuration Rule |
| Asks for a token or a code | the key link was not opened on this device yet |

## Undo

`scripts/lab.sh website off` on the Spark takes it off the internet at once. To remove everything:
`cloudflared tunnel delete ar-vision-lab` on the Mac, and delete the `vision` DNS record.

## Tested, and not

- Tested on the Spark: key link in Safari's engine, wrong key refused, the headers Cloudflare sends, the
  live connection with the address `vision.matin.cc`, other websites refused, the way from the Docker
  network to the app, outgoing connection to Cloudflare's tunnel port 7844.
- Not tested: anything that needs the Cloudflare account, so steps 1 to 4, and the real iPhone.

When it works, tick the two boxes under "Now" in [TODO.md](../TODO.md) and push.
