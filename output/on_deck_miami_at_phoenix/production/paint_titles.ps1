param([Parameter(Mandatory=$true)][string]$JobFile)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$jobList = Get-Content -LiteralPath $JobFile -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($job in $jobList) {
    $bitmap = [Drawing.Bitmap]::new(1920, 1080, [Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [Drawing.Graphics]::FromImage($bitmap)
    $g.TextRenderingHint = 'AntiAliasGridFit'
    $align = [Drawing.StringFormat]::new()
    $align.Alignment = 'Center'
    $align.LineAlignment = 'Center'
    try {
        foreach ($label in $job.labels) {
            $message = $label[0]
            $y = [single](1080 * (1 - $label[1]))
            $size = [single](1080 * $label[2])
            $color = if ($label[3]) { [Drawing.Color]::FromArgb(235,194,120) } else { [Drawing.Color]::FromArgb(250,245,232) }
            $font = [Drawing.Font]::new('Arial', $size, [Drawing.FontStyle]::Bold, [Drawing.GraphicsUnit]::Pixel)
            $brush = [Drawing.SolidBrush]::new($color)
            try {
                $g.DrawString($message, $font, $brush, [Drawing.PointF]::new(960, $y), $align)
            } finally {
                $font.Dispose()
                $brush.Dispose()
            }
        }
        $bitmap.Save($job.file, [Drawing.Imaging.ImageFormat]::Png)
    } finally {
        $align.Dispose()
        $g.Dispose()
        $bitmap.Dispose()
    }
}
