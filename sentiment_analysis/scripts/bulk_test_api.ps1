# Bulk smoke / accuracy test for the Sentiment Service API.
# Usage:
#   1. Start the API first:
#        conda activate sentiment-transformer
#        cd C:\Users\Windows11\Desktop\7102GroupProject
#        $env:PYTHONPATH = "src"
#        $env:MODEL_ARTIFACT_PATH = "C:\Users\Windows11\Desktop\7102GroupProject\artifacts\transformer_sentiment_model"
#        uvicorn api.main:app --reload
#   2. Run this script from a second PowerShell window:
#        powershell -ExecutionPolicy Bypass -File scripts\bulk_test_api.ps1
#   Optional flags:
#        -BaseUrl "http://127.0.0.1:8000"
#        -OutputCsv "artifacts\bulk_test_results.csv"

param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$OutputCsv = ""
)

$ErrorActionPreference = "Stop"

# -------------------------------------------------------------------------
# Test cases. Each item has:
#   tag     : short identifier used in the output table
#   expect  : expected label (Positive / Negative / Neutral / "-" when ambiguous)
#   text    : text_content sent to the API
#   likes/shares/comments/impressions/rate/growth: social engagement stats
# -------------------------------------------------------------------------
$cases = @(
    @{ tag="P1"; expect="Positive"; text="Just received my order and I am absolutely blown away by the quality! Fast shipping, perfect packaging, exactly as described. Will definitely buy again!"; likes=245; shares=60; comments=33; impr=5800; rate=0.18; growth=0.12 },
    @{ tag="P2"; expect="Positive"; text="Been using this brand for 5 years now and they never let me down. Consistent quality, amazing customer service. My go-to choice forever!"; likes=412; shares=89; comments=47; impr=9500; rate=0.22; growth=0.18 },
    @{ tag="P3"; expect="Positive"; text="Honestly did not expect much but this product completely surprised me. Way better than I imagined. Highly recommend giving it a try!"; likes=178; shares=42; comments=25; impr=3400; rate=0.14; growth=0.09 },
    @{ tag="P4"; expect="Positive"; text="OMG best purchase ever!!! Absolutely love it!!!"; likes=95; shares=15; comments=8; impr=1800; rate=0.10; growth=0.05 },
    @{ tag="P5"; expect="Positive"; text="Bought this as a birthday gift for my mom and she literally cried happy tears. Thank you for making such beautiful products."; likes=523; shares=120; comments=88; impr=11200; rate=0.24; growth=0.20 },
    @{ tag="P6"; expect="Positive"; text="Worth every single penny. The build quality is excellent and it performs way beyond what the price suggests."; likes=210; shares=55; comments=30; impr=4200; rate=0.17; growth=0.11 },
    @{ tag="P7"; expect="Positive"; text="Had an issue with my order but the support team resolved it within an hour. Amazing response time and super friendly staff!"; likes=156; shares=38; comments=22; impr=3100; rate=0.13; growth=0.08 },
    @{ tag="P8"; expect="Positive"; text="Just finished my 30-day review and I am so impressed. Battery life exceeded expectations, screen is gorgeous, and the software updates are seamless."; likes=680; shares=145; comments=92; impr=14500; rate=0.26; growth=0.22 },

    @{ tag="N1"; expect="Negative"; text="Terrible experience. The product broke after two days and customer service refused to help. Complete waste of money. Do NOT buy this."; likes=18; shares=5; comments=42; impr=1500; rate=0.04; growth=-0.05 },
    @{ tag="N2"; expect="Negative"; text="I have been waiting 3 weeks for my refund and nobody responds to my emails. This is absolutely unacceptable. I will never shop here again."; likes=9; shares=3; comments=15; impr=800; rate=0.02; growth=-0.10 },
    @{ tag="N3"; expect="Negative"; text="The photos on the website are completely misleading. What I got looks nothing like the product advertised. Awful quality and poor materials."; likes=45; shares=20; comments=68; impr=2100; rate=0.07; growth=-0.12 },
    @{ tag="N4"; expect="Negative"; text="Battery dies in 3 hours. Screen flickers constantly. For this price it should be so much better. Really disappointed."; likes=32; shares=8; comments=25; impr=1200; rate=0.05; growth=-0.07 },
    @{ tag="N5"; expect="Negative"; text="Rude staff, long waiting times, and nobody actually solves your problem. Worst customer service I have ever dealt with."; likes=22; shares=6; comments=31; impr=950; rate=0.06; growth=-0.09 },
    @{ tag="N6"; expect="Negative"; text="Not worth the hype at all. I would not recommend this to anyone. Save your money and look elsewhere."; likes=28; shares=9; comments=20; impr=1100; rate=0.05; growth=-0.08 },
    @{ tag="N7"; expect="Negative"; text="Package arrived damaged and half the items were missing. Tried contacting the seller for 5 days with no reply. Horrible experience."; likes=14; shares=4; comments=18; impr=700; rate=0.03; growth=-0.06 },

    @{ tag="NE1"; expect="Neutral"; text="Our store will be closed on Monday for maintenance. Normal hours resume Tuesday at 9am. Thank you for your patience."; likes=35; shares=12; comments=5; impr=2100; rate=0.06; growth=0.00 },
    @{ tag="NE2"; expect="Neutral"; text="The product arrived on time. It works as described in the listing. Nothing special but does the job."; likes=22; shares=4; comments=6; impr=900; rate=0.05; growth=0.01 },
    @{ tag="NE3"; expect="Neutral"; text="Has anyone compared this model with the previous version? What are the main differences? Thinking about upgrading."; likes=45; shares=8; comments=62; impr=1800; rate=0.08; growth=0.02 },
    @{ tag="NE4"; expect="Neutral"; text="Just started using it yesterday. Still learning how all the features work. Need more time before I can give a proper opinion."; likes=18; shares=3; comments=9; impr=750; rate=0.04; growth=0.00 },
    @{ tag="NE5"; expect="Neutral"; text="For anyone asking, the current price is 49.99 and shipping takes about 5 to 7 business days. Available on the official website."; likes=67; shares=22; comments=14; impr=2400; rate=0.07; growth=0.01 },

    @{ tag="H1"; expect="Negative"; text="Oh great, another broken product. Just what I needed. Absolutely amazing quality, really."; likes=40; shares=12; comments=28; impr=1600; rate=0.06; growth=-0.04 },
    @{ tag="H2"; expect="-";        text="The packaging was awful and shipping took forever, but honestly the product itself is really good and works great."; likes=82; shares=18; comments=24; impr=2600; rate=0.09; growth=0.03 },
    @{ tag="H3"; expect="Positive"; text="I cannot say I am not satisfied. It is not bad at all actually."; likes=25; shares=4; comments=11; impr=900; rate=0.05; growth=0.02 },
    @{ tag="H4"; expect="-";        text="Meh."; likes=5; shares=1; comments=2; impr=200; rate=0.03; growth=0.00 },
    @{ tag="H5"; expect="Negative"; text="THIS IS THE WORST THING I HAVE EVER BOUGHT!!! TOTAL WASTE OF MONEY!!!"; likes=38; shares=14; comments=56; impr=1900; rate=0.08; growth=-0.11 }
)

# -------------------------------------------------------------------------
# Health check
# -------------------------------------------------------------------------
Write-Host ""
Write-Host "[1/3] Checking API health at $BaseUrl/health ..." -ForegroundColor Cyan
try {
    $health = Invoke-RestMethod -Uri "$BaseUrl/health" -Method Get -TimeoutSec 10
    Write-Host "  status      : $($health.status)"
    Write-Host "  model_name  : $($health.model_name)"
    Write-Host "  model_ver   : $($health.model_version)"
} catch {
    Write-Host "  API is not reachable. Start it first with 'uvicorn api.main:app --reload'." -ForegroundColor Red
    Write-Host "  $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# -------------------------------------------------------------------------
# Build batch payload
# -------------------------------------------------------------------------
Write-Host ""
Write-Host "[2/3] Sending $($cases.Count) records to $BaseUrl/batch_predict ..." -ForegroundColor Cyan

$records = foreach ($c in $cases) {
    @{
        text_content           = $c.text
        hashtags               = ""
        mentions               = ""
        keywords               = ""
        likes_count            = $c.likes
        shares_count           = $c.shares
        comments_count         = $c.comments
        impressions            = $c.impr
        engagement_rate        = $c.rate
        user_engagement_growth = $c.growth
    }
}

$body = @{ records = $records } | ConvertTo-Json -Depth 5
$sw = [System.Diagnostics.Stopwatch]::StartNew()
try {
    $response = Invoke-RestMethod -Uri "$BaseUrl/batch_predict" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120
} catch {
    Write-Host "  Request failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
$sw.Stop()
Write-Host ("  Completed in {0} ms (avg {1:N1} ms per record)" -f $sw.ElapsedMilliseconds, ($sw.ElapsedMilliseconds / $cases.Count))

# -------------------------------------------------------------------------
# Build result table with correctness markers
# -------------------------------------------------------------------------
$rows = for ($i = 0; $i -lt $cases.Count; $i++) {
    $predicted = $response[$i].predicted_label
    $expected  = $cases[$i].expect
    $match     = if ($expected -eq "-") { "n/a" } elseif ($predicted -eq $expected) { "OK" } else { "MISS" }
    $textPreview = if ($cases[$i].text.Length -gt 60) { $cases[$i].text.Substring(0, 60) + "..." } else { $cases[$i].text }
    [PSCustomObject]@{
        Tag      = $cases[$i].tag
        Expect   = $expected
        Predict  = $predicted
        Check    = $match
        Pos      = [math]::Round($response[$i].positive_score, 3)
        Neg      = [math]::Round($response[$i].negative_score, 3)
        Neu      = [math]::Round($response[$i].neutral_score, 3)
        Ref      = [math]::Round($response[$i].referral_score, 3)
        Comm     = [math]::Round($response[$i].community_score, 3)
        Disc     = [math]::Round($response[$i].discussion_score, 3)
        Text     = $textPreview
    }
}

Write-Host ""
Write-Host "[3/3] Results:" -ForegroundColor Cyan
$rows | Format-Table -AutoSize

# -------------------------------------------------------------------------
# Summary: accuracy on cases with known expected labels
# -------------------------------------------------------------------------
$scored = $rows | Where-Object { $_.Check -ne "n/a" }
$total  = $scored.Count
$hit    = ($scored | Where-Object { $_.Check -eq "OK" }).Count
$acc    = if ($total -gt 0) { [math]::Round(100.0 * $hit / $total, 2) } else { 0 }

Write-Host ("Accuracy: {0} / {1} = {2}%" -f $hit, $total, $acc) -ForegroundColor Yellow

$missed = $rows | Where-Object { $_.Check -eq "MISS" }
if ($missed.Count -gt 0) {
    Write-Host ""
    Write-Host "Misclassified cases:" -ForegroundColor Yellow
    $missed | Format-Table Tag, Expect, Predict, Pos, Neg, Neu, Text -AutoSize
}

# -------------------------------------------------------------------------
# Optional CSV export
# -------------------------------------------------------------------------
if ($OutputCsv) {
    $rows | Export-Csv -Path $OutputCsv -NoTypeInformation -Encoding UTF8
    Write-Host ""
    Write-Host "Results saved to $OutputCsv" -ForegroundColor Green
}
