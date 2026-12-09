param(
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [string]$Triplet = $env:VCPKG_DEFAULT_TRIPLET,
    [string]$OverlayPorts = ''
)

$ErrorActionPreference = 'Stop'

if (-not $VcpkgRoot) {
    $VcpkgRoot = 'C:\vcpkg'
}
if (-not $Triplet) {
    $Triplet = 'x64-windows'
}
if (-not $OverlayPorts) {
    $repositoryRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
    $OverlayPorts = Join-Path $repositoryRoot 'infra\vcpkg-ports'
}

$vcpkg = Join-Path $VcpkgRoot 'vcpkg.exe'
$prefix = Join-Path $VcpkgRoot "installed\$Triplet"
$libaecOverlay = Join-Path $OverlayPorts 'libaec\vcpkg.json'

if (-not (Test-Path -LiteralPath $vcpkg)) {
    throw "vcpkg.exe was not found at $vcpkg"
}
if (-not (Test-Path -LiteralPath $libaecOverlay)) {
    throw "RunMat's libaec overlay was not found at $libaecOverlay"
}

function Install-VcpkgPackage {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Package,
        [string]$PackageTriplet = $Triplet,
        [string[]]$ExtraArguments = @(),
        [int]$MaximumAttempts = 3
    )

    for ($attempt = 1; $attempt -le $MaximumAttempts; $attempt++) {
        # Keep installed SDKs, downloaded tools, binary caches and build logs.
        # Completed native objects and package-staging copies are disposable.
        & $vcpkg install "${Package}:$PackageTriplet" "--overlay-ports=$OverlayPorts" `
            --clean-buildtrees-after-build --clean-packages-after-build @ExtraArguments
        if ($LASTEXITCODE -eq 0) {
            return
        }

        if ($attempt -eq $MaximumAttempts) {
            throw "vcpkg install ${Package}:$PackageTriplet failed after $MaximumAttempts attempts"
        }

        $delaySeconds = 15 * [Math]::Pow(2, $attempt - 1)
        Write-Warning "vcpkg install ${Package}:$PackageTriplet failed on attempt $attempt of $MaximumAttempts; retrying in $delaySeconds seconds"
        Start-Sleep -Seconds $delaySeconds
    }
}

# pkgconf runs on the build host, including when the requested libraries target
# another architecture. The pinned port verifies its source checksum; static
# linkage keeps this setup tool independent of the target's runtime DLLs.
$pkgconfTriplet = switch ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()) {
    'X64' { 'x64-windows-static' }
    'Arm64' { 'arm64-windows-static' }
    'X86' { 'x86-windows-static' }
    default { throw 'Unsupported Windows host architecture for pkgconf' }
}
Install-VcpkgPackage -Package 'pkgconf' -PackageTriplet $pkgconfTriplet
$pkgconf = Join-Path $VcpkgRoot "installed\$pkgconfTriplet\tools\pkgconf\pkgconf.exe"
if (-not (Test-Path -LiteralPath $pkgconf -PathType Leaf)) {
    throw "The managed pkgconf executable is missing: $pkgconf"
}
$pkgconfVersion = (Get-Content -LiteralPath (Join-Path $VcpkgRoot 'ports\pkgconf\vcpkg.json') -Raw | ConvertFrom-Json).version
$actualPkgconfVersion = & $pkgconf --version
if ($LASTEXITCODE -ne 0 -or $actualPkgconfVersion.Trim() -ne $pkgconfVersion) {
    throw "Expected managed pkgconf $pkgconfVersion, found $actualPkgconfVersion"
}
$env:PKG_CONFIG = $pkgconf

# OpenCASCADE is pinned to infra/OCCT_VERSION through the opencascade port in the overlay. A persistent
# or restored vcpkg root can hold another version: remove it so the loop below installs the pinned one.
$pinnedOcctVersion = (Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\OCCT_VERSION') -Raw).Trim()
if (-not (Test-Path -LiteralPath (Join-Path $OverlayPorts 'opencascade\vcpkg.json'))) {
    throw "RunMat's pinned opencascade overlay was not found under $OverlayPorts"
}

function Get-OcctHeaderVersion {
    $header = Join-Path $prefix 'include\opencascade\Standard_Version.hxx'
    if (-not (Test-Path -LiteralPath $header)) {
        return $null
    }
    $match = Select-String -LiteralPath $header -Pattern '^\s*#\s*define\s+OCC_VERSION_COMPLETE\s+"([^"]+)"' |
        Select-Object -First 1
    if ($match) {
        return $match.Matches[0].Groups[1].Value
    }
    return $null
}

$installedOcctVersion = Get-OcctHeaderVersion
if ($installedOcctVersion -and $installedOcctVersion -ne $pinnedOcctVersion) {
    Write-Host "opencascade: vcpkg root holds $installedOcctVersion; replacing it with the pinned $pinnedOcctVersion"
    & $vcpkg remove "opencascade:$Triplet" --recurse "--overlay-ports=$OverlayPorts"
    if ($LASTEXITCODE -ne 0) {
        throw "vcpkg remove opencascade:$Triplet failed with exit code $LASTEXITCODE"
    }
}

$opencascadeExtraArguments = @()
if ($Triplet -eq 'arm64-windows') {
    $opencascadeExtraArguments = @('--allow-unsupported')
}

$packageSpecifications = @(
    [pscustomobject]@{
        Name = 'openblas'
        RequiredArtifacts = @('lib\openblas.lib')
        ExtraArguments = @()
    },
    [pscustomobject]@{
        Name = 'clapack'
        RequiredArtifacts = @('lib\lapack.lib')
        ExtraArguments = @()
    },
    [pscustomobject]@{
        Name = 'zeromq'
        RequiredArtifacts = @('include\zmq.h', 'lib\pkgconfig\libzmq.pc')
        ExtraArguments = @()
    },
    [pscustomobject]@{
        Name = 'hdf5'
        RequiredArtifacts = @('include\H5pubconf.h', 'lib\hdf5.lib', 'bin\hdf5.dll')
        ExtraArguments = @()
    },
    [pscustomobject]@{
        Name = 'opencascade'
        RequiredArtifacts = @('include\opencascade', 'lib\TKBRep.lib')
        ExtraArguments = $opencascadeExtraArguments
    }
)

foreach ($specification in $packageSpecifications) {
    $missingArtifacts = @(
        foreach ($relativePath in $specification.RequiredArtifacts) {
            $path = Join-Path $prefix $relativePath
            if (-not (Test-Path -LiteralPath $path)) {
                $path
            }
        }
    )

    if ($missingArtifacts.Count -eq 0) {
        Write-Host "$($specification.Name): required artifacts are already installed"
        continue
    }

    Write-Host "$($specification.Name): installing because these artifacts are missing:"
    $missingArtifacts | ForEach-Object { Write-Host "  $_" }
    Install-VcpkgPackage `
        -Package $specification.Name `
        -ExtraArguments $specification.ExtraArguments
}

$requiredArtifacts = @(
    'include\zmq.h',
    'include\H5pubconf.h',
    'include\opencascade',
    'lib\openblas.lib',
    'lib\lapack.lib',
    'lib\hdf5.lib',
    'bin\hdf5.dll',
    'lib\TKBRep.lib',
    'lib\pkgconfig\libzmq.pc'
)

foreach ($relativePath in $requiredArtifacts) {
    $path = Join-Path $prefix $relativePath
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required Windows dependency artifact is missing after vcpkg maintenance: $path"
    }
}

$installedOcctVersion = Get-OcctHeaderVersion
if ($installedOcctVersion -ne $pinnedOcctVersion) {
    throw "OpenCASCADE in $prefix is $installedOcctVersion; RunMat pins $pinnedOcctVersion (infra/OCCT_VERSION)"
}
Write-Host "opencascade: $installedOcctVersion, the pinned version"

$zmqImportLibraries = @(
    Get-ChildItem -LiteralPath (Join-Path $prefix 'lib') -Filter '*zmq*.lib' -File -ErrorAction SilentlyContinue
)
if ($zmqImportLibraries.Count -eq 0) {
    throw "Required ZeroMQ import library is missing under $(Join-Path $prefix 'lib')"
}

Write-Host "Windows vcpkg dependencies are ready under $prefix"
