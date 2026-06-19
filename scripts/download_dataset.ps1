$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$rawDirectory = Join-Path $projectRoot "data\raw"
$zipPath = Join-Path $rawDirectory "brain-tumor-mri-dataset.zip"
$extractDirectory = Join-Path $rawDirectory "kaggle_original"
$downloadUrl = "https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset"
$expectedBytes = 164670110

New-Item -ItemType Directory -Path $rawDirectory -Force | Out-Null
New-Item -ItemType Directory -Path $extractDirectory -Force | Out-Null

if (-not (Test-Path -LiteralPath $zipPath) -or
    (Get-Item -LiteralPath $zipPath).Length -ne $expectedBytes) {
    Write-Host "Descargando Brain Tumor MRI Dataset..."
    & curl.exe -L --fail --retry 5 --retry-delay 3 -C - -o $zipPath $downloadUrl
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo descargar el dataset."
    }
} else {
    Write-Host "El archivo ZIP ya existe."
}

if ((Get-Item -LiteralPath $zipPath).Length -ne $expectedBytes) {
    throw "El archivo descargado no tiene el tamano esperado."
}

$trainingDirectory = Join-Path $extractDirectory "Training"
$testingDirectory = Join-Path $extractDirectory "Testing"

if (-not (Test-Path -LiteralPath $trainingDirectory) -or
    -not (Test-Path -LiteralPath $testingDirectory)) {
    Write-Host "Extrayendo dataset..."
    Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDirectory -Force
} else {
    Write-Host "El dataset ya esta extraido."
}

Write-Host "Dataset disponible en $extractDirectory"
