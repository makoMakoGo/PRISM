#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"
$SimaxDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $SimaxDir
$BuildDir = Join-Path $RepoRoot "build\simax_latex"
$OutPdf = Join-Path $SimaxDir "All_Real_ZEigenpairs_Symmetric_Tensors_SIMAX.pdf"

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

Push-Location $SimaxDir
try {
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$BuildDir" main.tex | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Get-Content "$BuildDir\main.log" -Tail 40
            throw "pdflatex failed on pass $pass."
        }
    }
    Copy-Item "$BuildDir\main.pdf" $OutPdf -Force
} finally {
    Pop-Location
}

Write-Host "Successfully compiled SIMAX manuscript: $OutPdf"
