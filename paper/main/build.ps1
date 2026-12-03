#!/usr/bin/env pwsh
# Build the focused main manuscript. Output: main/output/main.pdf (ignored by git)
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
$Out = Join-Path $Here "output"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Push-Location $Here
try {
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$Out" main.tex | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Get-Content (Join-Path $Out "main.log") -Tail 40
            throw "pdflatex failed on pass $pass."
        }
    }
} finally {
    Pop-Location
}
Write-Host "Built $Out\main.pdf"
