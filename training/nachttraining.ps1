# Viria-Nachttraining starten.
#   Rechtsklick -> "Mit PowerShell ausfuehren", oder im Terminal:  .\training\nachttraining.ps1
#   Optionen:  .\training\nachttraining.ps1 -Stunden 10 -Prozesse 6
# Strg+C beendet sauber (Checkpoint wird gespeichert). Nochmal starten = dort weitermachen.
param(
  [double]$Stunden = 8,
  [int]$Prozesse = 4,
  [string]$Name = "nacht"
)
$ErrorActionPreference = "Stop"
$viria = Split-Path -Parent $PSScriptRoot
Set-Location $viria
Write-Host "Baue den Umgebungsserver aus der aktuellen Engine..." -ForegroundColor Cyan
npm run --silent build:env
Set-Location "$viria\training"
Write-Host "Training startet: $Stunden Stunden, $Prozesse Prozesse. Ergebnisse: training\ergebnisse\$Name" -ForegroundColor Cyan
python -u train_nacht.py --stunden $Stunden --prozesse $Prozesse --name $Name
Write-Host "Fertig. Lernkurve: training\ergebnisse\$Name\verlauf.csv" -ForegroundColor Green
Read-Host "Enter zum Schliessen"
