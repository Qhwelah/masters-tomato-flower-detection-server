# Run the flower detector over Tailscale with smolvm

FastAPI and YOLO run on the Sun Lab host. The Pi reaches Tailscale inside
smolvm on TCP port 8000. Inside the VM, `socat` forwards that traffic to the
host's FastAPI Unix socket. The Pi's `curl` request to `/model-versions` verified
the connection.

## Start or recover the gateway

The lab host needs smolvm, read/write access to `/dev/kvm`, and the project's
Python environment. The Pi should already be signed in to the same tailnet.
smolvm installs into your lab account and pulls Alpine directly. See the
[smolvm installation guide](https://www.smolmachines.com/docs/guides/skills/install).

In a lab terminal, activate the project's Python environment and run this from
the repo root. Leave this terminal running.

```bash
./start_flower_tailnet.sh api
```

In a second lab terminal, run this from the repo root:

```bash
./start_flower_tailnet.sh
```

The script creates `flower-tailnet` if it is missing, starts it if stopped,
and brings up Tailscale and the socket bridge. Open the login URL in a browser
if prompted. A VM that still has its Tailscale state normally keeps its login.
A recreated VM needs a fresh login and can get a new Tailscale IP. The script
prints the URL to test from the Pi.

On the Pi, replace `100.x.y.z` with the IP printed by the script. Run the
detector client using the project's Python environment.

```bash
curl -fsS http://100.x.y.z:8000/model-versions
python -m flower_classifier.run_detector_client http://100.x.y.z:8000
```

## Manual setup

In the first **lab host** terminal, activate the Python environment from the
repo root and start FastAPI:

```bash
install -d -m 700 "$HOME/.local/run/flower-detector"
python -m uvicorn flower_classifier.detector_server.api:app \
  --uds "$HOME/.local/run/flower-detector/api.sock"
```

In another **lab host** terminal, check the socket. Create the VM once, then
start it and enter the guest shell:

```bash
curl -fsS --unix-socket "$HOME/.local/run/flower-detector/api.sock" \
  http://localhost/model-versions

smolvm machine create --name flower-tailnet --net --image alpine:3.23 \
  --mount-socket "$HOME/.local/run/flower-detector/api.sock:/run/flower-api.sock"
smolvm machine start --name flower-tailnet
smolvm machine exec -it --name flower-tailnet -- /bin/sh
```

**Inside the VM**, install the packages on a fresh VM. Start the daemon if
`pidof tailscaled` shows no running instance:

```sh
apk add --no-cache \
  --repository https://dl-cdn.alpinelinux.org/alpine/v3.23/community \
  tailscale socat curl

mkdir -p /var/lib/tailscale
nohup tailscaled --tun=userspace-networking \
  --state=/var/lib/tailscale/tailscaled.state \
  --socket=/run/tailscaled.sock \
  </dev/null >/tmp/flower-tailscaled.log 2>&1 &
```

Still **inside the VM**, join the tailnet and open the login URL if prompted:

```sh
tailscale --socket=/run/tailscaled.sock up \
  --hostname=flower-detector-lab --accept-dns=false --timeout=3m
```

Start the bridge if it is down. Once the guest's `curl` returns JSON, publish
the port and print the IP to use on the Pi:

```sh
nohup socat TCP-LISTEN:8000,bind=127.0.0.1,reuseaddr,fork \
  UNIX-CONNECT:/run/flower-api.sock \
  </dev/null >/tmp/flower-socat.log 2>&1 &

curl -fsS http://127.0.0.1:8000/model-versions
tailscale --socket=/run/tailscaled.sock serve --bg \
  --tcp=8000 tcp://127.0.0.1:8000
tailscale --socket=/run/tailscaled.sock ip -4
```

## If a step stalls

- If `tailscale up` waits silently, retry from the interactive guest shell.
  The daemon runs in the background so a long-lived `machine exec` does not
  hold its session open. Check `/tmp/flower-tailscaled.log` inside the VM if
  login times out.
- If the host socket check passes but the guest check fails, inspect
  `/tmp/flower-socat.log` in the guest. If FastAPI was restarted, restart the
  VM to reestablish the socket mount, then run the gateway script again.
- If the guest check passes but the Pi check fails, verify the gateway IP and
  that the Pi's tailnet policy allows TCP port 8000 to the VM.
  See [Tailscale Serve TCP forwarding](https://tailscale.com/docs/reference/examples/serve).
