# AURALIS Quick Start

AURALIS is an AI-based digital speech-enhancement prototype using DeepFilterNet2. The runner below processes a WAV file or records a short microphone segment, enhances it, and saves the result.

> This is segment-based processing. It is not yet zero-latency streaming, physical active-noise-cancellation hardware, or proof of embedded real-time performance.

## 1. Windows laptop setup

Open PowerShell in the repository root (\`C:\Users\kunal\AURALIS\`).

Use the existing Python 3.12 virtual environment if available:

\`\`\`powershell
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
\`\`\`

If the environment does not exist, create it with Python 3.12:

\`\`\`powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
\`\`\`

Install the project dependencies:

\`\`\`powershell
python -m pip install -r requirements.txt
\`\`\`

If these packages are already installed in the active environment, do not reinstall them unnecessarily.

## 2. Run AURALIS on a WAV file

\`\`\`powershell
python auralis_run.py enhance "C:\path\to\input.wav" -o "results\enhanced.wav"
\`\`\`

The first run may download DeepFilterNet2 model assets. The output is written at the model's expected sample rate (normally 48 kHz).

To play the enhanced WAV after processing:

\`\`\`powershell
python auralis_run.py enhance "C:\path\to\input.wav" -o "results\enhanced.wav" --play
\`\`\`

## 3. Record and enhance a microphone segment

\`\`\`powershell
python auralis_run.py mic --seconds 5 --play
\`\`\`

This records the actual sound reaching the selected microphone, enhances the recorded segment, saves both raw and enhanced WAV files under \`results\auralis_run\`, and plays the enhanced result. It is not continuous real-time streaming; playback starts after processing finishes.

If the default microphone or output is wrong, list devices:

\`\`\`powershell
python auralis_run.py devices
\`\`\`

Then pass the device index, for example:

\`\`\`powershell
python auralis_run.py mic --input-device 1 --output-device 4 --seconds 5 --play
\`\`\`

Replace \`1\` and \`4\` with the actual indexes shown on your machine.

## 4. Existing dashboard demo

The older GUI demonstration remains at \`demo/AURALIS_DEMO.py\`. It expects local noise assets at \`data/noise/...\`, which are not included in the public repository because datasets/audio assets are kept out of Git. Use the commands above for a self-contained WAV/microphone workflow that does not need those noise files.

## 5. Current project status

- Laptop WAV enhancement: run using the \`enhance\` command.
- Microphone segment enhancement: run using the \`mic\` command.
- Controlled benchmark numbers in the repository are offline results and should be cited as such.
- Embedded deployment requires a supported Linux ARM64 runtime and board-specific audio/inference measurements. Do not claim it is complete until it has been run on the actual board.
