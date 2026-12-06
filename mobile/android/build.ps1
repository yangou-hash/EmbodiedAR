param(
    [string]$JavaHome = "",
    [string]$SdkPlatform = "",
    [string]$BuildTools = "",
    [string]$OutputDirectory = "",
    [string]$KeyStore = "",
    [uri]$Endpoint,
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$releaseHome = Join-Path $env:LOCALAPPDATA 'EmbodiedAR'
$tools = Join-Path $releaseHome 'sdk'
if (!$JavaHome) {
    $JavaHome = (Get-ChildItem -LiteralPath $tools -Directory -Filter 'jdk-17*' | Select-Object -First 1).FullName
}
if (!$SdkPlatform) { $SdkPlatform = Join-Path $tools 'android-35' }
if (!$BuildTools) { $BuildTools = Join-Path $tools 'build-tools-36.0.0' }
if (!$JavaHome -or !(Test-Path -LiteralPath (Join-Path $JavaHome 'bin\javac.exe'))) {
    throw 'Java 17 SDK is missing. Pass -JavaHome.'
}
$jar = Join-Path $SdkPlatform 'android.jar'
$buildRoot = (Resolve-Path -LiteralPath $env:TEMP).Path
$work = Join-Path $buildRoot ('embodiedar-android-' + [guid]::NewGuid().ToString('N'))
$output = if ($OutputDirectory) { [IO.Path]::GetFullPath($OutputDirectory) } else { Join-Path $releaseHome 'releases' }
$assets = Join-Path $work 'assets'
$classes = Join-Path $work 'classes'
$dex = Join-Path $work 'dex'
New-Item -ItemType Directory -Force -Path $work,$output,$assets,$classes,$dex | Out-Null
$env:JAVA_HOME = $JavaHome

function Run([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Build command failed ($LASTEXITCODE) in $Program." }
}

try {
    $resource = Join-Path $work 'resource.apk'
    $unsigned = Join-Path $work 'unsigned.apk'
    $aligned = Join-Path $work 'aligned.apk'
    $apk = Join-Path $output 'EmbodiedAR.apk'
    $key = if ($KeyStore) { $KeyStore } else { Join-Path $releaseHome 'keys/embodiedar.jks' }
    if (!(Test-Path -LiteralPath $key)) { throw 'Signing key missing. Pass -KeyStore.' }
    $password = if ($env:EMBODIEDAR_KEYSTORE_PASSWORD) { $env:EMBODIEDAR_KEYSTORE_PASSWORD } else { 'android' }
    Copy-Item -LiteralPath (Join-Path $root 'mobile\web') -Destination $assets -Recurse
    Copy-Item -LiteralPath (Join-Path $root 'protocol\workspace.json') -Destination (Join-Path $assets 'web')
    if ($Endpoint) {
        if (!$Endpoint.IsAbsoluteUri -or $Endpoint.Scheme -notin @('http','https') -or
            $Endpoint.PathAndQuery -ne '/' -or $Endpoint.UserInfo -or $Endpoint.Fragment) {
            throw 'Endpoint must be an HTTP(S) server origin.'
        }
        $configPath = Join-Path $assets 'web\workspace.json'
        $config = Get-Content -Raw -LiteralPath $configPath | ConvertFrom-Json -AsHashtable
        $config['mobile_api_base'] = $Endpoint.GetLeftPart([UriPartial]::Authority)
        [IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json -Depth 20), [Text.UTF8Encoding]::new($false))
    }
    $source = (Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'src') -Recurse -Filter '*.java').FullName
    $manifest = Join-Path $PSScriptRoot 'AndroidManifest.xml'
    $package = 'org.embodiedar.v1'
    $compiled = Join-Path $work 'resources.zip'
    Run (Join-Path $BuildTools 'aapt2.exe') @('compile','--dir',(Join-Path $PSScriptRoot 'res'),'-o',$compiled)
    $resources = @($compiled)
    Run (Join-Path $BuildTools 'aapt2.exe') (@('link','-o',$resource,'--manifest',$manifest,'-I',$jar) + $resources)
    Run (Join-Path $JavaHome 'bin\javac.exe') (@('--release','8','-encoding','UTF-8','-classpath',$jar,'-d',$classes) + $source)
    $classFiles = (Get-ChildItem -LiteralPath $classes -Recurse -Filter '*.class').FullName
    Run (Join-Path $BuildTools 'd8.bat') (@('--min-api','26','--lib',$jar,'--output',$dex) + $classFiles)
    Copy-Item -LiteralPath $resource -Destination $unsigned
    Run (Get-Command python).Source @((Join-Path $PSScriptRoot 'pack_assets.py'),$unsigned,$assets,(Join-Path $dex 'classes.dex'))
    Run (Join-Path $BuildTools 'zipalign.exe') @('-f','4',$unsigned,$aligned)
    $env:EMBODIEDAR_SIGN_PASS = $password
    Run (Join-Path $BuildTools 'apksigner.bat') @('sign','--ks',$key,'--ks-pass','env:EMBODIEDAR_SIGN_PASS','--v4-signing-enabled','false','--out',$apk,$aligned)
    Run (Join-Path $BuildTools 'apksigner.bat') @('verify','--verbose',$apk)
    if ($Install) {
        $adb = Join-Path $tools 'platform-tools\adb.exe'
        $env:ADB_LIBUSB = '1'
        Run $adb @('install','-r','-g',$apk)
        Run $adb @('shell','am','start','-n',"$package/org.embodiedar.demo.MainActivity")
    }
    Write-Host $apk
} finally {
    Remove-Item Env:EMBODIEDAR_SIGN_PASS -ErrorAction SilentlyContinue
    $resolvedWork = (Resolve-Path -LiteralPath $work -ErrorAction SilentlyContinue).Path
    if ($resolvedWork -and [IO.Path]::GetDirectoryName($resolvedWork) -eq $buildRoot -and
        [IO.Path]::GetFileName($resolvedWork) -like 'embodiedar-android-*') {
        Remove-Item -LiteralPath $resolvedWork -Recurse -Force
    }
}
