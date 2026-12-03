param([string]$MediaDir = (Join-Path $PSScriptRoot 'media'))
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$logoDir = 'C:\Users\earld\Scripts\Sim Baseball Vision\ABL Logos'
$scriptsDir = 'C:\Users\earld\Scripts'
$cardDir = Join-Path $scriptsDir 'Sim Baseball Vision\Baseball Matters\1981-08-01 Trade Deadline'
$saveDir = 'C:\Users\earld\OneDrive\Documents\Out of the Park Developments\OOTP Baseball 26\saved_games\Action Baseball League.lg'
$MediaDir = (New-Item -ItemType Directory -Force $MediaDir).FullName

function Stage($source, $name) {
    $target = Join-Path $MediaDir $name
    if (!(Test-Path -LiteralPath $target)) {
        Copy-Item -LiteralPath $source -Destination $target
    }
}
Stage (Join-Path $cardDir 'On Deck_ Vintage Baseball Pregame Title Card.png') 'On Deck Gold Title.png'
Stage (Join-Path $scriptsDir 'mp4\SBV Stinger - Blur.mp4') 'SBV Stinger - Blur.mp4'
Stage (Join-Path $scriptsDir 'SBV Production\ABL-John_On_Deck_Mia_at_Pho.wav') 'On Deck Narration.wav'
Stage 'E:\Pixabay Music\Broadcast Music\black-scorpion-music-diamond-123319.mp3' 'Diamond original 123319.mp3'
Stage 'C:\Users\earld\Documents\ABL Players Baseball Cards Fronts\Pat Watters 91 1B MIA.jpg' 'Watters source card.jpg'
Stage (Join-Path $cardDir '01 Player Cards\PHO Alex Monge 26 LF PHO.png') 'Monge source card.png'

function Save-Canvas($name, $paint) {
    $canvas = [Drawing.Bitmap]::new(1920, 1080, [Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [Drawing.Graphics]::FromImage($canvas)
    try {
        $g.SmoothingMode = 'AntiAlias'
        $g.InterpolationMode = 'HighQualityBicubic'
        $g.PixelOffsetMode = 'HighQuality'
        & $paint $g
        $target = Join-Path $MediaDir $name
        $canvas.Save($target, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $g.Dispose()
        $canvas.Dispose()
    }
}

function Draw-Shape($g, $color, $x, $y, $w, $h) {
    $brush = [Drawing.SolidBrush]::new($color)
    try { $g.FillRectangle($brush, $x, $y, $w, $h) } finally { $brush.Dispose() }
}

function Draw-Logo($g, $file, $x, $y, $edge) {
    $image = [Drawing.Bitmap]::new((Join-Path $logoDir $file))
    $clip = [Drawing.Drawing2D.GraphicsPath]::new()
    $state = $g.Save()
    try {
        $clip.AddEllipse([single]($x + 2), [single]($y + 2), [single]($edge - 4), [single]($edge - 4))
        $g.SetClip($clip)
        $g.DrawImage($image, [Drawing.Rectangle]::new($x, $y, $edge, $edge))
    } finally {
        $g.Restore($state)
        $clip.Dispose()
        $image.Dispose()
    }
}

$badges = @{
    MIA='Miami_Hurricanes_gold.png'; PHO='Phoenix_Firebirds.png'
    CHA='Charlotte_Colonels.png'; SFS='San_Francisco_Warriors.png'
    CHI='Chicago_Fire.png'; BOS='Boston_Patriots.png'
    HOU='Houston_Mavericks.png'; PHI='Philadelphia_Fury.png'; LV='Las_Vegas_Gamblers.png'
}
foreach ($club in $badges.Keys) {
    Save-Canvas "$club badge.png" { param($g) Draw-Logo $g $badges[$club] 465 45 990 }
}
foreach ($pair in @('MIA PHO','CHI CHA','BOS HOU','PHI LV','CHA MIA')) {
    $left,$right = $pair.Split(' ')
    Save-Canvas "$left $right badges.png" {
        param($g)
        Draw-Logo $g $badges[$left] 270 205 560
        Draw-Logo $g $badges[$right] 1090 205 560
    }
}

$gold = [Drawing.Color]::FromArgb(255, 200, 154, 78)
$cream = [Drawing.Color]::FromArgb(255, 228, 206, 157)
$dark = [Drawing.Color]::FromArgb(246, 15, 13, 11)
$navy = [Drawing.Color]::FromArgb(255, 10, 26, 43)
$red = [Drawing.Color]::FromArgb(255, 83, 25, 22)
Save-Canvas 'Opaque black.png' { param($g) $g.Clear([Drawing.Color]::Black) }
Save-Canvas 'Editorial footer.png' {
    param($g)
    Draw-Shape $g $gold 377 854 1166 112
    Draw-Shape $g $dark 379 856 1162 108
}
Save-Canvas 'Replay recap footer.png' {
    param($g)
    Draw-Shape $g $gold 377 798 1166 172
    Draw-Shape $g $dark 379 800 1162 168
}
Save-Canvas 'Native insert footer.png' {
    param($g)
    Draw-Shape $g $gold 377 941 1166 103
    Draw-Shape $g $dark 379 943 1162 99
}
foreach ($player in @(
    @{Name='Pat Watters'; ID=1972; Color=$navy},
    @{Name='Dwayne Postell'; ID=9405; Color=$navy},
    @{Name='Daniel Vega'; ID=8655; Color=$navy},
    @{Name='Alex Monge'; ID=5242; Color=$red},
    @{Name='Tony Zacate'; ID=1440; Color=$red}
)) {
    $name = $player.Name
    $portrait = Join-Path $saveDir "news\html\images\person_pictures\player_$($player.ID).png"
    Stage $portrait "$name verified portrait.png"
    Save-Canvas "$name portrait card.png" {
        param($g)
        Draw-Shape $g $gold 655 56 610 967
        Draw-Shape $g $player.Color 660 61 600 957
        Draw-Shape $g $cream 730 175 460 646
        Draw-Shape $g ([Drawing.Color]::FromArgb(255, 41, 37, 29)) 735 180 450 636
        $image = [Drawing.Bitmap]::new($portrait)
        try {
            $source = [Drawing.Rectangle]::new(0, 0, $image.Width, $image.Height)
            if ($name -in @('Pat Watters', 'Alex Monge')) {
                $filename = if ($name -eq 'Pat Watters') { 'Watters source card.jpg' } else { 'Monge source card.png' }
                $image.Dispose()
                $image = [Drawing.Bitmap]::new((Join-Path $MediaDir $filename))
                $source = [Drawing.Rectangle]::new(34, 45, 169, 245)
            }
            $g.DrawImage($image, [Drawing.Rectangle]::new(735, 180, 450, 636), $source, 'Pixel')
        } finally { $image.Dispose() }
    }
}
