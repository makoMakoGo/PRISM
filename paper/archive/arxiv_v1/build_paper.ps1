#!/usr/bin/env pwsh
# Local manuscript build script (kept local in manuscript/, not pushed to GitHub).
# Compiles manuscript/latex/main.tex -> manuscript/output/pdf/PRISM_Complete_Z_Eigenpairs.pdf

$ErrorActionPreference = "Stop"
$MsRoot = $PSScriptRoot
$RepoRoot = Split-Path -Parent $MsRoot
$LatexDir = Join-Path $MsRoot "latex"
$BuildDir = Join-Path $RepoRoot "build\latex"
$OutPdfDir = Join-Path $MsRoot "output\pdf"
$ArxivStage = Join-Path $RepoRoot "build\arxiv_stage"
$ArxivZip = Join-Path $MsRoot "output\arxiv_submission.zip"

New-Item -ItemType Directory -Force -Path $BuildDir, $OutPdfDir | Out-Null

Push-Location $LatexDir
try {
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$BuildDir" "-jobname=PRISM_Complete_Z_Eigenpairs" main.tex | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "pdflatex failed on pass $pass. Check $BuildDir\PRISM_Complete_Z_Eigenpairs.log"
        }
    }
    Copy-Item "$BuildDir\PRISM_Complete_Z_Eigenpairs.pdf" "$OutPdfDir\PRISM_Complete_Z_Eigenpairs.pdf" -Force
} finally {
    Pop-Location
}

if (Test-Path $ArxivStage) { Remove-Item $ArxivStage -Recurse -Force }
New-Item -ItemType Directory -Force -Path "$ArxivStage\figures" | Out-Null
Copy-Item "$LatexDir\main.tex" "$ArxivStage\main.tex" -Force
Copy-Item "$LatexDir\figures\prism_overview.pdf" "$ArxivStage\figures\prism_overview.pdf" -Force
if (Test-Path $ArxivZip) { Remove-Item $ArxivZip -Force }
Compress-Archive -Path "$ArxivStage\*" -DestinationPath $ArxivZip -Force

Write-Host "Compiled PDF:      $OutPdfDir\PRISM_Complete_Z_Eigenpairs.pdf"
Write-Host "arXiv upload zip:  $ArxivZip"
