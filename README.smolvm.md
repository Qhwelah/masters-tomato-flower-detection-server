# Run the flower detector over Tailscale with smolvm

FastAPI and YOLO run on the Sun Lab host. The Pi reaches Tailscale inside
smolvm on TCP port 8000. Inside the VM, `socat` forwards that traffic to the
host's FastAPI Unix socket. The Pi's `curl` request to `/model-versions` verified
the connection.

## Start or recover the gateway

The lab host needs smolvm, read/write access to `/dev/kvm`, and `uv`.
The Pi should already be signed in to the same tailnet.
smolvm installs into your lab account and pulls Alpine directly. See the
[smolvm installation guide](https://www.smolmachines.com/docs/guides/skills/install).

On Raspberry Pi OS Lite, install `libgl1` before starting the detector client.
The OpenCV Python package needs the `libGL.so.1` library it provides.

```bash
sudo apt update
sudo apt install libgl1
```

On a Debian or Ubuntu lab host, install `tmux` if you want capability for the detector 
server to keep running when you disconnect from SSH:

```bash
sudo apt update
sudo apt install tmux
```


In a lab terminal, run this from the repo root. Leave the server running.

```bash
uv run detector-server --transport sock
```

Socket mode binds to `~/.local/run/flower-detector/api.sock`. For local IPv4,
use `uv run detector-server --transport ipv4` or omit the option to listen on
`127.0.0.1:8000`.

In a second lab terminal, run this from the repo root:

```bash
./start_flower_tailnet.sh
```

The script creates `flower-tailnet` if it is missing, starts it if stopped,
and brings up Tailscale and the socket bridge. Open the login URL in a browser
if prompted. A VM that still has its Tailscale state normally keeps its login.
A recreated VM needs a fresh login and can get a new Tailscale IP. The script
prints the URL to test from the Pi.

On the Pi, run these from the repo root. Replace `100.x.y.z` with the IP
printed by the script.

```bash
curl -fsS http://100.x.y.z:8000/model-versions
uv run detector-client http://100.x.y.z:8000
```

To verify CUDA on the lab host from the Pi, run:

```bash
curl -fsS http://100.x.y.z:8000/health/cuda
```

The endpoint runs a PyTorch CUDA operation and returns the GPU name on success
or HTTP 503 if the check fails. The evaluation report shows the device YOLO
used for prediction.

The client discovers checkpoints on the server and evaluates them one at a time
in filename order. Use `--max-models 3` to run up to three checkpoints, or
`--model CHECKPOINT` to run a specific checkpoint. By default it runs every
available checkpoint. Use `--active-model` to evaluate only the checkpoint
already loaded on the server. The command fails if no model is loaded.

## Run locally over IPv4

Start the server in one terminal and run the client in a second terminal on
the same machine. Both commands run from the repo root.

```bash
uv run detector-server --transport ipv4
```

```bash
uv run detector-client http://127.0.0.1:8000
```

## Compare latency across models

Bring the saved local and remote evaluation results onto the same machine,
then run:

```bash
uv run detector-report --local results/local-evaluation --remote results/remote-evaluation
```

Add `--combined` to include a third chart in the PDF and export
`detection-combined_latency.png` and `.svg` alongside the separate charts.
This option requires both sources. Each YOLO version groups local scales on
the left and remote scales on the right. Labels show rounded round-trip
milliseconds per image. N/A marks a missing result.

Each input can be a results directory, a specific run directory, or a
`per_image.csv` file. Use just `--local` or `--remote` if only one mode is
available. Point to specific runs when a results directory mixes hardware or
evaluation settings. The report uses saved timings without rerunning inference.

The command prints a new report directory under `results/client-comparisons`.
It contains PNG and SVG charts, CSV summaries, and a widescreen
`latency_slides.pdf` with one slide per supplied mode. The graphs group bars
by YOLO version and color them by scale. Full bar height is the time from the
client's classification request to receiving the response. The solid portion
is YOLO inference. Both graphs use the same latency axis when generated
together.

By default the report averages per-image timings within each completed
checkpoint run, then averages those run means for each model. Each run gets
equal weight. Use `--statistic median` to take the median at both steps.
The CSVs also include the server-side classification time.

## Manual setup

In the first **lab host** terminal, start FastAPI from the repo root:

```bash
uv run detector-server --transport sock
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

## Shut down or remove the gateway

For a routine shutdown, run this on the **lab host**, then press Ctrl+C in
the FastAPI terminal. Stopping the VM keeps its disk and Tailscale login for
the next run.

```bash
smolvm machine stop --name flower-tailnet
```

To remove the gateway permanently, log it out while the VM is running, then
stop and delete it from the **lab host**. If it is already stopped, start it
and run `./start_flower_tailnet.sh` to bring up `tailscaled` before logging out.

```bash
smolvm machine exec --name flower-tailnet -- \
  tailscale --socket=/run/tailscaled.sock logout
smolvm machine stop --name flower-tailnet
smolvm machine delete --name flower-tailnet --force
```

Deletion discards the VM's installed packages and local state. If the VM is
already gone or logout fails, remove the old `flower-detector-lab` device
from the Tailscale admin console. The next rebuild will need a fresh sign-in.
See the [smolvm Tailscale cleanup guide](https://smolmachines.com/docs/guides/tailscale#leave-the-tailnet).

After FastAPI has stopped, you can remove its socket if it was left behind:

```bash
rm -f -- "$HOME/.local/run/flower-detector/api.sock"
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
