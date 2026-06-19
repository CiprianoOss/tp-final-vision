$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "No existe el entorno virtual en $python"
}

$experiments = @(
    @{
        Config = "configs/custom_cnn.yaml"
        Checkpoint = "artifacts/checkpoints/custom_cnn_best.pt"
    },
    @{
        Config = "configs/resnet18_frozen.yaml"
        Checkpoint = "artifacts/checkpoints/resnet18_frozen_best.pt"
    },
    @{
        Config = "configs/resnet18_full_finetune.yaml"
        Checkpoint = "artifacts/checkpoints/resnet18_full_finetune_best.pt"
    },
    @{
        Config = "configs/resnet18_no_augmentation.yaml"
        Checkpoint = "artifacts/checkpoints/resnet18_no_augmentation_best.pt"
    },
    @{
        Config = "configs/resnet18_strong_augmentation.yaml"
        Checkpoint = "artifacts/checkpoints/resnet18_strong_augmentation_best.pt"
    }
)

Push-Location $projectRoot
try {
    foreach ($experiment in $experiments) {
        Write-Host ""
        Write-Host "Entrenando $($experiment.Config)" -ForegroundColor Cyan
        & $python -u -m src.training.train --config $experiment.Config
        if ($LASTEXITCODE -ne 0) {
            throw "Fallo el entrenamiento de $($experiment.Config)"
        }

        Write-Host "Evaluando sobre validation..." -ForegroundColor Cyan
        & $python -m src.evaluation.evaluate `
            --config $experiment.Config `
            --checkpoint $experiment.Checkpoint `
            --split validation
        if ($LASTEXITCODE -ne 0) {
            throw "Fallo la evaluacion de $($experiment.Config)"
        }
    }

    & $python -m src.evaluation.compare_experiments
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo generar la tabla comparativa."
    }
}
finally {
    Pop-Location
}
