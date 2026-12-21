# PowerShell 7. Keep archived runs read-only and store new traces under ../tmp.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$project = (Resolve-Path "$root/../../..").ProviderPath
$cache = Join-Path (Split-Path $project) 'tmp'
$work = Join-Path $cache 'finqa-trt-bench'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$oldPath = $env:PYTHONPATH
$oldOutput = $env:FINQA_OUTPUT
$oldUtf = $env:PYTHONUTF8
$env:PYTHONPATH = "$(Join-Path $cache 'finqa-qwen-deps');$project"
$env:PYTHONUTF8 = '1'
$bench = Join-Path $root 'bench.py'
$env:FINQA_OUTPUT = (New-Item -ItemType Directory -Path (Join-Path $work $stamp) -Force).FullName
try {
    python -u $bench projected
    if ($LASTEXITCODE -ne 0) { throw 'Reference benchmark failed.' }
    $source = (Get-FileHash -LiteralPath "$work/vocabulary.json").Hash
    $allowed = (Get-FileHash -LiteralPath "$root/service/vocabulary.json").Hash
    if ($source -ne $allowed) { throw 'Projected vocabularies differ.' }
    Start-Sleep -Seconds 4
    $base = python $bench idle
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read GPU memory.' }
    $existing = docker ps -a --filter 'name=^/finqa-trt-online$' --format '{{.Names}}'
    if ($LASTEXITCODE -ne 0) { throw 'Cannot contact Docker.' }
    if ($existing) {
        $c = (docker inspect finqa-trt-online | ConvertFrom-Json)[0]
        $model = ($c.Mounts | Where-Object Destination -eq '/model').Source
        if ($c.State.Running -or $c.Config.Image -ne 'finqa-trt-base:cu128' -or
            $c.HostConfig.NetworkMode -ne 'none' -or $model -notmatch 'finqa-trt-bench[/\\]merged$') {
            throw 'Expected the stopped local benchmark container. Refusing to change another container.'
        }
        docker start finqa-trt-online
    } else {
        docker run --name finqa-trt-online --network none --gpus all --cpus 10 --memory 36g --shm-size 3g `
            --mount "type=volume,src=finqa-trt-uv,dst=/cache/runtime,volume-subpath=runtime,readonly" `
            --mount "type=bind,src=$work\merged,dst=/model,readonly" `
            --mount "type=bind,src=$root\service,dst=/bench,readonly" `
            -d --entrypoint /bin/bash finqa-trt-base:cu128 /bench/start.sh
    }
    if ($LASTEXITCODE -ne 0) { throw 'Container did not start.' }
    try {
        $started = docker inspect --format '{{.State.StartedAt}}' finqa-trt-online
        for ($attempt=1; $attempt -le 150; $attempt++) {
            $log = docker logs --since $started finqa-trt-online 2>&1
            if ($log -match 'FINQA_READY') { break }
            if ((docker inspect --format '{{.State.Running}}' finqa-trt-online) -ne 'true') { break }
            Start-Sleep -Seconds 2
        }
        if (-not ($log -match 'FINQA_READY')) { throw 'See docker logs finqa-trt-online' }
        python -u $bench trt $base
        if ($LASTEXITCODE -ne 0) { throw 'TensorRT-LLM benchmark failed.' }
    } finally {
        docker stop --timeout 5 finqa-trt-online
    }
    python (Join-Path $root 'compare.py')
    if ($LASTEXITCODE -ne 0) { throw 'Comparison failed.' }
    Write-Output $env:FINQA_OUTPUT
} finally {
    $env:FINQA_OUTPUT = $oldOutput
    $env:PYTHONPATH = $oldPath
    $env:PYTHONUTF8 = $oldUtf
}
