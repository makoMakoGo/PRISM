#!/usr/bin/env pwsh
# Compile latex/main.tex into output/pdf/PRISM_Certified_Z_Eigenpairs.pdf
# and package output/arxiv_submission.zip for direct arXiv / Overleaf upload.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$LatexDir = Join-Path $RepoRoot "latex"
$BuildDir = Join-Path $RepoRoot "build\latex"
$OutPdfDir = Join-Path $RepoRoot "output\pdf"
$ArxivStage = Join-Path $RepoRoot "build\arxiv_stage"
$ArxivZip = Join-Path $RepoRoot "output\arxiv_submission.zip"

New-Item -ItemType Directory -Force -Path $BuildDir, $OutPdfDir | Out-Null

Push-Location $LatexDir
try {
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$BuildDir" "-jobname=PRISM_Certified_Z_Eigenpairs" main.tex | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "pdflatex failed on pass $pass. Check $BuildDir\PRISM_Certified_Z_Eigenpairs.log"
        }
    }
    Copy-Item "$BuildDir\PRISM_Certified_Z_Eigenpairs.pdf" "$OutPdfDir\PRISM_Certified_Z_Eigenpairs.pdf" -Force
} finally {
    Pop-Location
}

if (Test-Path $ArxivStage) { Remove-Item $ArxivStage -Recurse -Force }
New-Item -ItemType Directory -Force -Path "$ArxivStage\figures" | Out-Null
Copy-Item "$LatexDir\main.tex" "$ArxivStage\main.tex" -Force
Copy-Item "$LatexDir\figures\prism_overview.pdf" "$ArxivStage\figures\prism_overview.pdf" -Force
if (Test-Path $ArxivZip) { Remove-Item $ArxivZip -Force }
Compress-Archive -Path "$ArxivStage\*" -DestinationPath $ArxivZip -Force

Write-Host "Compiled PDF:      $OutPdfDir\PRISM_Certified_Z_Eigenpairs.pdf"
Write-Host "arXiv upload zip:  $ArxivZip"
