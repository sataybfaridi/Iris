Add-Type -AssemblyName System.Speech
$outDir = Join-Path $PSScriptRoot "..\assets\announce"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = 0

$started = Join-Path $outDir "recording_started.wav"
$synth.SetOutputToWaveFile($started)
$synth.Speak("Recording started.")

$saved = Join-Path $outDir "recording_saved.wav"
$synth.SetOutputToWaveFile($saved)
$synth.Speak("Recording saved.")

$synth.Dispose()
Get-ChildItem $outDir | Select-Object Name, Length
