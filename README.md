# Handiwork

**Teach your Mac a task once. Handiwork can replay it locally without calling a model.**

![Handiwork dragging footage into Shotcut and replaying the edit on a new clip](docs/img/shotcut-replay.gif)

[Watch the 30-second Shotcut demo](docs/img/shotcut-demo.mp4) · [Run the same benchmark in a Mac VM](eval-bench/vm/README.md#weekly-shotcut-edit-explicit-vm-task)

In this sped-up recording, Handiwork learns a six-second video edit, then repeats it with new footage and a new title. The first edit took 36 model calls. Both replays passed the export check with zero model calls, including one with the editor window moved.

Handiwork saves a successful demonstration or model run as a *skill* when it can identify the controls and actions. On replay it looks for the same controls using macOS Accessibility, image fingerprints and positions relative to the window. If it loses a target, it can ask a model to repair that step. When it cannot verify the action, it stops.

Handiwork can click, double-click, right-click, hover, drag, type, press shortcuts and scroll. A hover can reveal a hidden handle or row action before the next step. For a drag, the preview shows where the pointer will grab and release. Hold Option to copy or Shift to constrain movement while recording in apps that support those gestures.

Handiwork is also a tool for coding agents. Its plugin lets **Claude Code, Codex or any MCP client** operate the Mac apps that have no API: change a setting, export a file, click through a native dialog.

It always shows its plan on screen before it moves the pointer, and you keep the brakes:
- moving your mouse stops it at once;
- **Esc** cancels a plan;
- a step it recognizes as sending, paying or deleting waits for you to press **Space**.

> **[v0.2.1 alpha](https://github.com/zukhriddingit/handiwork/releases/tag/v0.2.1).** Build from source on macOS 15 or later on Apple silicon. Start with a disposable file, leave Autopilot off and read [Limits](#limits) before trying an important task.

**New in Quick Prompt** · [Live](#live-window-questions-experimental) can follow a changing window. [Talk and Replay](#talk-and-replay-in-quick-prompt-experimental) let you find a saved task by voice or text and run it locally.

## Install

On an Apple silicon Mac running macOS 15 or later, paste this into Terminal. Keep the checkout after installation. Setup builds the app and offers to connect each coding agent it finds.

```bash
git clone https://github.com/zukhriddingit/handiwork.git && cd handiwork && ./install.sh
```

For your first run, choose **None** for the model and leave **Autopilot off**. Grant Accessibility and Screen Recording when prompted. Answer yes to the agents you want in **Step 6**. If you already did that, skip the commands below.

### Connect Claude Code or Codex

Already installed Handiwork? Run one of these in Terminal from any folder. The corresponding CLI must be on your PATH.

**Claude Code**

```bash
handiwork connect claude
```

**Codex**

```bash
handiwork connect codex
```

**Both** (connect every supported CLI found on this Mac)

```bash
handiwork connect
```

Start a **new agent session** and try this read-only check.

> Use Handiwork's status tool and list my saved tasks. Don't open an app or run a task.

If the command is missing, reopen Terminal after setup. Run `handiwork doctor` to check the app and permissions. The standard install reads its local token automatically. [Manual plugin commands and other MCP clients](plugins/handiwork/README.md)

### What setup does

`install.sh` checks your Mac, builds the menu-bar app into `~/Applications/Handiwork.app`, and installs the `handiwork` command. Then `handiwork setup` walks you through the rest. It first creates the private API token, then:
1. **Model.** Press Return on a new install to choose **None**. You can record a task by showing it and replay it locally without an API key. For learning from a prompt or repairing a changed step, choose Anthropic, OpenAI or a model server on your Mac. Change this later with `handiwork model`. On an existing install, Return keeps your saved choice.
2. **Autopilot**, off by default. Off, every plan waits for Space. On, safe steps run by themselves.
3. **Start at login**.
4. **Permissions.** Turn on Handiwork under System Settings > Privacy & Security > **Accessibility** and **Screen Recording**.
5. **Coding agents.** Install the plugin in Claude Code and Codex if they are on your Mac.

You need:
- **Apple's Command Line Tools** (free): the installer asks macOS to install them if they are missing.
- **[uv](https://docs.astral.sh/uv/)**: the installer offers to install it.
- Nothing needs `sudo`.

To update, `git pull` and run `./install.sh` again. If the app changed, macOS asks for the permissions again; a free local signing certificate avoids that (see [CONTRIBUTING.md](CONTRIBUTING.md#keeping-permissions-across-rebuilds)).

Open a new Terminal window if the installer updated your shell settings. Run `handiwork status` to check that the app and core are connected, then `handiwork doctor` to check the two permissions. The installer builds and signs the app locally. There is no notarized app download for this alpha.

## Use it

### From Claude Code, Codex or another agent

Ask in plain words, and the agent decides when Handiwork is the right tool:

> Use Handiwork to turn on Dark Mode in System Settings.

> With Handiwork, rotate the image open in Preview and export it as PNG.

The agent sees whether a learned skill exists, runs it, and reads the result. If a step needs your approval, Handiwork waits for Space on your Mac, and the agent tells you so. [Connect Claude Code or Codex](#connect-claude-code-or-codex) or run `handiwork connect print` to see the MCP settings for another client.

### From Terminal

```bash
handiwork run "Turn on Dark Mode" --app "System Settings"
```

`--app` brings the app to the front first. Handiwork replays a learned task if one matches; otherwise the model learns it, and the next run replays it. `handiwork skills` lists what it has learned, and `handiwork run --skill ID` replays one by its ID.

### Teach it by showing

**Try a 20% discount in Calculator.** Choose **None** for the model during setup. Open Calculator in Basic mode and enter `85` before recording. Leave Autopilot off.

1. Press **Option + Shift + R** and wait for **REC**. Click **×**, **0**, the decimal separator, **8**, then **=**. The result should be **68**. Press **Option + Shift + R** again to stop.
2. Clear Calculator and enter `120`. Keep Calculator in front. Open the Handiwork menu, choose **Replay in This App…**, then select the five-step recording.
3. Check the plan shown over Calculator. Press **Space** to approve or **Esc** to cancel. Keep your hands off the mouse while it runs.
4. Look for **96**. You supplied a new price. Handiwork repeated just the multiplication because you entered the first price before starting the recording.

This example used an English-language Mac on macOS 26.6.2. If a dialog appears or a button cannot be verified, cancel and check the starting screen before retrying.

You can also run `handiwork replay` in Terminal and enter a task number. Return on a blank answer cancels. Both pickers use recorded values, always ask for approval even with Autopilot on and stop if the saved steps need model repair. For scripts, use `handiwork skills` to find the ID, `handiwork skills show ID` to inspect it, and `handiwork run --skill ID --ask --no-repair` to replay with the same safeguards.

**Record another task**

1. Run `handiwork record start "Export the report as PDF"` and press Space on the bar that appears on your Mac. Or choose **Start Recording** in Handiwork's menu-bar menu (**⌥⇧R**), which starts at once.
2. Do the task once, by hand.
3. Run `handiwork record stop`, or choose **Stop Recording** (**⌥⇧R**).

From then on, the task replays with no model call, even with no model set up. Typed values become parameters you can change: `handiwork run --skill ID --param file=Q3.pdf`. A recording started from the menu gets a dated name. A coding agent can record for you too (`start_recording`); it asks on your Mac first, the same way.

### From the menu bar

**Replay in This App…** lists tasks saved for the app you are using. With the target window in front, open Handiwork’s menu and choose this command. Select a saved task for the current app. Check the numbered plan and press **Space** to approve or **Esc** to cancel. This route uses saved values, keeps model repair off and asks for approval even if Autopilot is on. If you cannot see the command, check `handiwork doctor` or use `handiwork replay` from Terminal.

If Terminal cannot tell which copy of an app owns the window, bring your intended window forward and use **Replay in This App…**. For apps such as Shotcut that run a launcher and a separate editor, the installed command can bring the editor forward when it is the only process with a visible window.

**Quick Prompt** (**⌃⌥Space**) asks Handiwork to do something in the app in front of you.

### Live window questions (experimental)

1. Run `handiwork model` and explicitly select a vision model. Use a running, OpenAI-compatible local server on loopback with image and structured JSON support, or use a hosted model with your own key. Live is unavailable with None, Auto or a custom cloud gateway.
2. Open Calculator and enter **144**. Press **Control + Option + Space** and choose **Live**. Type “What number is on the display?” or use **Talk** and review the transcript.
3. Check the app and model. Choose **Start Live** for local inference or **Share with** the named cloud provider. Change the number in Calculator. The answer should update without another question. Type a follow-up and press **Return** to ask again.
4. To do something, enter your own instruction and choose **Plan task…**. This ends Live and starts a separate **Act** request with the normal app context and model costs described below. Read each preview. Press **Space** to approve or **Esc** to cancel. If the run succeeds and Handiwork can save a skill, find it under **Replay**.

Live checks one window roughly twice a second and sends changed snapshots as the model becomes available. It filters small changes such as a blinking text cursor. It can miss fine or brief changes and answers may lag or be wrong. A new question requests a fresh image. **Stop** ends the session. Changing apps or windows also stops it. Each session lasts at most 90 seconds or 30 local requests or six hosted requests, whichever applies first. There is no automatic sharing when you reopen Live.

**Try a local model.** With `uv` installed, run this in a separate Terminal and leave it open. The first run downloads several GB. Use a Mac with enough spare unified memory. We tested on a 24 GB Mac.

```bash
uvx --from mlx-vlm==0.8.0 mlx_vlm.server --model mlx-community/Qwen3.5-9B-4bit --host 127.0.0.1 --port 18791 --max-tokens 360
```

In `handiwork model`, choose **A model server on this Mac**, enter `http://127.0.0.1:18791/v1` and use `mlx-community/Qwen3.5-9B-4bit` for the model name. Local calls time out after eight seconds. A cold start or complex task may exceed that limit. Wait for the model to load, then reopen Live. Try a direct request such as “Click the 7 button once” in Calculator. Use **Replay** to select a saved task by name if you rephrase it.

### Talk and Replay in Quick Prompt (experimental)

Try a short task you have saved, such as “Style the title” in TextEdit.

1. Bring the target app forward, press **Control + Option + Space** and choose **Replay**.
2. Type the saved task name, or choose **Talk** with an empty field. Wait for **Listening**, speak the name, then choose **Finish**. The first time, approve Microphone if you want to use Talk, then reopen the prompt and choose Talk again.
3. Check or edit the transcript. Select a result to preview the plan. **Return** previews a unique, exact name, ignoring capitalization, extra spaces and a trailing period. Partial speech cannot start a task.
4. Read the steps. Press **Space** to approve or **Esc** to cancel. Replay uses saved values and leaves model repair off.

**Talk** uses Apple's on-device US English speech recognition. It requires a build with Xcode 26 or newer, macOS 26 or later and installed speech assets. It is optional. If unavailable, type or use [macOS Dictation](https://support.apple.com/guide/mac-help/use-dictation-mh40584/mac), which follows your system’s own speech and privacy settings. Talk stops when you finish or cancel. After 30 seconds it discards the unfinished request.

Talk also fills in **Act**, **Guide** and **Explain**. Pressing Return there may send text and the active app’s context, including screenshots, to your configured model. Voice commands entered with Talk request manual plan approval even when Autopilot is on. The speech code adapts [Skyfall](THIRD_PARTY_NOTICES.md). Handiwork does not send microphone audio or a continuous desktop feed to a model.

### The `handiwork` command

| Command | What it does |
|---|---|
| `handiwork setup` | First-run setup; safe to run again |
| `handiwork run "TASK" [--app APP]` | Does a task: replays a learned skill, or learns it |
| `handiwork replay` | Choose a saved task by number and approve a local replay without model repair |
| `handiwork record start "NAME"` / `stop` | Learns a task by watching you do it once |
| `handiwork status` | What is running, permissions, model, Autopilot |
| `handiwork doctor` | Checks everything and says how to fix what isn't right |
| `handiwork start` / `stop` / `restart` `[core\|app]` | Controls the background core and the menu-bar app |
| `handiwork autopilot on\|off` | Lets safe steps run without Space, or not |
| `handiwork sensitive [add\|rm APP]` | Lists, or changes, the apps where every plan waits for Space |
| `handiwork model` | Changes the model or its key |
| `handiwork connect [claude\|codex\|print]` | Installs the plugin in a coding agent, or prints the MCP settings |
| `handiwork skills` / `show ID` / `rm ID` | Lists learned tasks, shows one's steps, or deletes one |
| `handiwork memory clear` | Forgets what Handiwork noted about how you use your apps |
| `handiwork logs [core\|app] [-f]` | Shows the logs |
| `handiwork dashboard` | Opens a local page with the live accessibility tree, skills and recent runs |
| `handiwork uninstall [--purge]` | Removes the app and its background services |

## Safety

Handiwork acts with your mouse and keyboard, so its brakes run inside the app on your Mac, not in the model:

- **It shows the plan first.** Numbered targets and a path appear before the pointer moves.
- **You can always stop it.** Move your mouse more than 18 points, or press Esc, and it stops at once. The check runs inside the app and waits for nothing else.
- **Only your keyboard approves.** Space counts only when it comes from the keyboard; a Space sent by a script is ignored. No API approves a plan.
- **Destructive steps wait for Space.** Handiwork labels a step destructive when its control or keys mean delete, send, pay, overwrite or `rm`. Dragging onto Trash, Bin or a delete target also waits for Space. Autopilot never runs such a step by itself. The labels come from English words, so treat this as a safety net rather than a guarantee: keep Autopilot off where a wrong click is costly.
- **Autopilot is your choice, on your Mac.** It is off until you turn it on, in the menu bar or with `handiwork autopilot on` in your own terminal. A request from an agent or a model can ask for Autopilot but cannot turn it on. (A coding agent that runs shell commands on your Mac could change this setting like any other, so keep your agent asking before it runs commands.)
- **Fast Replay is optional and off by default.** For a familiar saved skill, turn on **Fast Replay** in the menu bar. With Autopilot enabled, the first plan still gets a 400 ms preview and a 120 ms pointer approach. Only a follow-up automatic plan of the replay, after an automatic plan in the same app whose every step succeeded, gets a 100 ms preview and approaches its clicks and drags in 48 ms instead of 120 ms. You have less time to intervene. After Esc, a mouse takeover, a cleared path, a failed or unfinished plan, a plan approved with Space, a repair or a switch of apps, the next plan is back to 400 ms and 120 ms. Required Space approvals, drag holds and drag travel stay the same. Headless runs (`--no-overlay`) never use Fast Replay.
- **Sensitive apps always wait for Space:**
  - Terminal, iTerm2, Warp, Ghostty, kitty, Alacritty and WezTerm;
  - 1Password, Bitwarden, KeePassXC, Passwords and Keychain Access;
  - System Settings, Disk Utility and Activity Monitor.

  A terminal inside an editor (VS Code, Cursor) is not on the list, and neither are password managers in a browser. Add any app with `handiwork sensitive add "App Name"`.
- **Skills learned in a browser remember their site** (a website, or a browser page such as `chrome://settings`). Replaying one anywhere else waits for Space and says why. In a browser, a skill with no known site always waits.
- **An agent cannot record you quietly.** When an agent (or `handiwork record start`) asks to record, a bar on your Mac asks first: Space starts, Esc declines. While recording, the menu bar shows REC.
- **The local API is locked down.**
  - It listens on `127.0.0.1` only.
  - Every request needs a private token (in `~/.config/handiwork/token`, readable only by you). The exceptions are `/health` and the dashboard's static page.
  - Requests from web pages and other hosts are refused.

[SECURITY.md](SECURITY.md) has the threat model and how to report a vulnerability.

## Privacy: what leaves your Mac

- **When Handiwork learns or repairs with a cloud model,** it sends that model's provider (Anthropic or OpenAI) the following, under your own API key:
  - a screenshot of the front window;
  - a close-up around the pointer;
  - the window's accessibility tree (control names and visible text);
  - your request.
- **A replay that needs no repair sends nothing anywhere and costs nothing.** If a step broke because the app changed, the repair is a model call like the ones above. Choose a local model server, or none, if a replay must never leave your Mac.
- **Live** sends a JPEG of the selected window, the current question and the previous answer to the model you approve. Hosted requests can cost money. Avoid sensitive content, including other tabs in that window. Handiwork keeps Live frames in memory only. The provider or local server may log requests. Stop cannot recall a request already sent.
- **Local inference** stays on your Mac when your server runs locally and does not forward data. Verify how your server handles requests.
- **On your Mac,** skills and memory live in `~/Library/Application Support/Handiwork/`.
  - A skill keeps the text you typed while teaching it, except in password fields. Other secrets you type, such as a one-time code or an API key in a normal field, are kept.
  - `handiwork skills show ID` lists exactly what a skill holds.
  - While it runs, the app reads the control under your pointer a few times a second for its hover help. That stays on your Mac, between the app and the core.
- **Settings and keys** are in `~/.config/handiwork/`, readable only by you. These files are not encrypted, and backups such as Time Machine include them.
- **Handiwork has no telemetry** and talks to no server of its own.

## How it works

```
 Handiwork.app (Swift, menu bar)       handiwork core (Python, local)         your coding agent
 reads the accessibility tree   <-->   plans, compiles and replays    <-->    handiwork MCP server
 captures the front window             skills and optional model repair       (Claude Code, Codex,
 draws the plan, posts input                                                    any MCP client)
 kill switch, Space gate               remembers per-app habits
            WebSocket, 127.0.0.1                     REST, 127.0.0.1, token
```

- To find a step's target on replay, Handiwork tries three things in order:
  1. the accessibility selector (role, identifier, name, ancestors);
  2. the image fingerprint near where the target should be;
  3. its stored position in the window.

  When a target or result changes, Handiwork can ask the model for help. It checks the repair before saving it. A run can require multiple repairs.
- Every message between the parts is defined once in [`shared/schemas/`](shared/schemas/).
- [docs/architecture.md](docs/architecture.md) has more.

## Results

The reported benchmark in [`eval-bench/`](eval-bench/) covered **31 tasks in 12 apps** including System Settings, Finder, Preview, TextEdit, Notes, Calendar, Automator, Safari, Chrome, VS Code, Cursor and Shotcut, plus five local web apps. Each task runs three ways:
- **A:** the model sees only a screenshot;
- **B:** the model sees the accessibility tree and a marked screenshot;
- **C:** Handiwork: learn once, then replay.

Three newer drag tasks sit outside these results. The local board checks that a card reached Review and the right person was assigned. The two Shotcut tasks check a timeline fade and a weekly edit with different clips, titles and export names. Both run in a disposable macOS VM.

Replays run against changed interfaces: controls moved, renamed, ids renamed, an unexpected popup, a different appearance or data, or all at once.

On the final run (Claude Haiku 5.5, in a macOS VM: 327 measured runs and 19 verification runs, $1.15 in all):

| | Passed | Median time when it passed |
|---|---|---|
| A: screenshot only | 90 / 109 | 20.4 s |
| B: accessibility tree + marked screenshot | 107 / 109 | 19.2 s |
| **C: Handiwork** | **109 / 109** | **8.8 s** |

Of arm C's 78 replays, 59 made **no model call**, and the other 19 were repaired after a drift. Arm B's two failures were the destructive gate working: the model clicked a delete button, and nobody pressed Space. During that run, a test harness pressed Space for the confirmations a task itself asks for. The method and every run are in [`docs/benchmark.md`](docs/benchmark.md).

## Limits

- **macOS 15+ on Apple silicon only.** Built from source; there is no signed download yet.
- **Tested mostly in a macOS VM** on one display. Multiple displays, Stage Manager and full-screen Spaces have had little real use.
- **Learning can fail before a skill is saved.** In eight fresh trials of the Shotcut task across development builds, three learned a verified skill. Four stopped at an unreadable Export button and one stopped after repeated clicks were proposed. All nine replays of the three saved skills passed, eight without a model call. The [demo](docs/img/shotcut-demo.mp4) shows an earlier successful run.
- **Deciding what counts as destructive is English-only.** On a Mac or a website in another language, a "Löschen" button is not recognized as delete. Keep Autopilot off there.
- **Apps with poor accessibility support** are harder: canvases, games, some Electron apps. Handiwork falls back to the image fingerprint and stored position, and repairs with the model more often.
- **A skill replays what it learned,** so check what it did the first few times. `handiwork skills rm ID` deletes one that learned the wrong thing.
- **A frozen web page can still cause a wrong click.** Handiwork checks a row again just before it clicks. If the page freezes for longer than that check waits (about half a second after Space, much less otherwise), then sorts as the click arrives, the click can land on another row. Check the result before continuing.
- **Interrupting a drag is best effort.** Handiwork sends Esc and releases the button at the starting point. An app that applies edits while dragging may keep them. Check the result before continuing.
- **Model calls cost money.** On the benchmark, Claude Haiku 5.5 cost about a third of a cent per run. A replay that needs no repair is free; `handiwork run --no-repair` makes a replay fail instead of calling the model.

## Development

```bash
make test        # every suite: schemas, Swift daemon, core, benchmark, MCP server
make dev         # run the core and the daemon from the checkout
make eval-sim    # the benchmark against a simulated Mac and a scripted model
(cd agent-core && uv run python tools/bench_library.py)  # offline replay menu lookups
(cd agent-core && uv run python tools/bench_ipc.py)  # offline message parsing and validation
```

- [CONTRIBUTING.md](CONTRIBUTING.md) has the layout and the rules (schemas first, every safety change gets a test).
- [`CLAUDE.md`](CLAUDE.md) (also `AGENTS.md`) is the contract for coding agents working on the repo.

## Origin

Handiwork began as **PHANTOM**, the final project of Team 7 in BU CAS CS 598 A1, "Agentic AI for Everything" (Fall 2026). Most of the code was written by AI coding agents (Claude, Codex) working to contracts the team wrote, and every change was reviewed and tested.

Related work:
- SkillDroid (Android) and ContractSkill also compile agent runs into reusable skills.
- Stagehand caches browser actions.
- agent-desktop and OpenClicky drive macOS through the accessibility tree.

Handiwork's contribution is the full loop on the Mac desktop (learn, compile, replay, repair, with on-device brakes) and the benchmark of which selector signal survives which kind of change.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE).
