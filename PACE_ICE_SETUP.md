# Setting up Claude Code on GT PACE ICE


## 1. SSH in

```bash
ssh <gt-username>@login-ice.pace.gatech.edu
```

Connect to the GT VPN (GlobalProtect) first.

## 2. Install Claude Code (no sudo)

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

This puts the `claude` binary in `~/.local/bin`. If `claude` isn't found afterwards, add that folder to your PATH:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
claude --version
```

If the installer doesn't work, use npm instead: run `module load nodejs` (check `module avail nodejs` for versions), then:

```bash
npm install -g @anthropic-ai/claude-code --prefix ~/.local
```

## 3. Log in from a headless session

Run `claude` inside your project directory. It will print a login URL. Open that URL in your laptop's browser, approve, and paste the code it gives you back into the terminal. Your credentials are saved under `~/.claude`, so you only need to do this once.

If you'd rather use an API key, run `export ANTHROPIC_API_KEY=...` instead.

## 4. Run it inside tmux

Normally, if your SSH connection drops (Wi-Fi blip, laptop sleeps, VPN times out), everything running in that terminal is killed, Claude Code included. tmux runs your terminal session on the server rather than inside your SSH connection, so it keeps running after you disconnect. Reconnect and reattach, and you're right where you left off, even mid-task.

```bash
tmux new -s claude      # then run `claude` inside
# reattach later: tmux attach -t claude
```

Useful keys (press `Ctrl-b`, release, then the key):

- `d`: detach on purpose (everything keeps running)
- `c`: open a new window, e.g. to watch `squeue` beside Claude
- `n` / `p`: next / previous window

PACE has several login nodes, and tmux sessions live on only one of them. Run `hostname` and note which node you're on, so you can SSH straight back to it.

tmux won't survive a node reboot or PACE's scheduled maintenance, but your conversation is still saved (see step 6).

## 5. Keep GPU work off the login node

Run Claude Code itself on the login node, since it's lightweight. Have it **submit jobs** for anything heavy, like `eval.py` runs, using `sbatch` or `salloc`. Example job script:

```bash
#!/bin/bash
#SBATCH -J gen0-eval
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o results/%x-%j.out
module load anaconda3
conda activate <your-env>
cd src && python eval.py --limit 5
```

Another option is to run `salloc --gres=gpu:1 -t 1:00:00` and start `claude` inside that allocation, so it can run code on a GPU directly.

## 6. Don't lose your chats

Claude Code saves every conversation to disk as it goes, in `~/.claude/projects/` (one folder per project directory, one `.jsonl` file per session). A dropped connection doesn't lose anything:

```bash
claude --continue   # reopen the most recent conversation in this directory
claude --resume     # pick from a list of past conversations
```

The real risk is **losing access to PACE itself**. For example, ICE access is tied to course enrollment and usually ends after the semester. To guard against that:

1. **Back up your transcripts to your laptop** every so often:

   ```bash
   # run on your laptop
   rsync -av <gt-username>@login-ice.pace.gatech.edu:~/.claude/projects/ ~/pace-claude-backup/
   ```

2. **To resume a backed-up chat on your laptop:** sessions are filed by the full path of the project folder, so they won't show up under a different path automatically. Copy the `.jsonl` files into the folder your laptop's copy of the repo uses, e.g. `~/.claude/projects/-Users-angelina-Documents-deep-learning-cs7643-project/`. Then run `claude --resume` from the repo. This generally works, but it isn't an officially documented workflow.

3. **Keep the things that matter outside the chat:**
   - Push your code to GitHub often.
   - Write down key decisions and context in a `CLAUDE.md` or notes file in the repo. Claude reads `CLAUDE.md` automatically at the start of every session, so a fresh session anywhere picks up that context.
   - Copy results you care about (`results/`) off scratch, since PACE scratch storage gets purged.

## Tips specific to this project

- **Home quota is small.** Model weights and datasets will fill it quickly, so point the HuggingFace cache at scratch (add this to `~/.bashrc`):

  ```bash
  export HF_HOME=~/scratch/hf_cache
  ```

- **Llama-3.2 is a gated model.** Run `huggingface-cli login` on the cluster once, or `download.py` will fail.
- **Create the output folders first** with `mkdir -p results data`. The scripts crash at the end without them.
- **VS Code alternative:** connect with Remote-SSH to `login-ice.pace.gatech.edu` and install the Claude Code extension on the remote side. Steps 2–3 still apply.

Quotas and module names change from semester to semester, so check the PACE ICE docs or run `pace-quota` to see your current limits.
