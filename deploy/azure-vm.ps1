<#
.SYNOPSIS
  Deploy OpenPitch to one small Azure Linux VM: Docker Compose + Caddy (automatic HTTPS) on the
  VM's free <label>.<region>.cloudapp.azure.com name. Creates billable resources.

.DESCRIPTION
  Why a VM rather than Container Apps / App Service: OpenPitch keeps its data in SQLite (WAL), and
  the network file shares those services mount for persistence break SQLite locking. One VM with a
  managed disk keeps the database on local storage and the ingester running 24/7.

  Creates: resource group, Ubuntu 24.04 VM (default Standard_B1ms, 32 GB; about $21 a month), Standard SSD OS disk, public IP
  with DNS label, NSG (80/443 open; SSH limited to the public IP of the machine running this script).

.EXAMPLE
  ./deploy/azure-vm.ps1 -DnsLabel my-openpitch
  ./deploy/azure-vm.ps1 -DnsLabel my-openpitch -Auth open      # no key needed, per-IP limits
  ./deploy/azure-vm.ps1 -DnsLabel my-openpitch -DbSnapshot C:\tmp\openpitch.db.gz
      # start from a gzipped copy of an existing database instead of downloading the history again
#>
param(
    [Parameter(Mandatory)][string]$DnsLabel,
    [string]$ResourceGroup = "rg-openpitch",
    [string]$Location = "eastus",
    [string]$VmSize = "Standard_B1ms",          # 1 vCPU, 2 GB: the server peaks at ~0.9 GB
    [int]$DiskGb = 32,
    [ValidateSet("keys", "open")][string]$Auth = "keys",
    [string]$VmName = "openpitch-vm",
    [string]$DbSnapshot = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$fqdn = "$DnsLabel.$Location.cloudapp.azure.com"

Write-Host "Subscription:" (az account show --query "{name:name,id:id}" -o tsv)
az group create -n $ResourceGroup -l $Location -o none

az vm create -g $ResourceGroup -n $VmName --image Ubuntu2404 --size $VmSize `
    --admin-username openpitch --generate-ssh-keys `
    --public-ip-address-dns-name $DnsLabel --public-ip-sku Standard `
    --os-disk-size-gb $DiskGb --storage-sku StandardSSD_LRS `
    --custom-data "$PSScriptRoot/cloud-init.yaml" --nsg-rule SSH -o none

$myIp = (Invoke-RestMethod -Uri "https://api.ipify.org")
$nsg = az network nsg list -g $ResourceGroup --query "[0].name" -o tsv
az network nsg rule update -g $ResourceGroup --nsg-name $nsg -n default-allow-ssh --source-address-prefixes "$myIp/32" -o none
az vm open-port -g $ResourceGroup -n $VmName --port 80,443 --priority 1010 -o none

Write-Host "Waiting for cloud-init (Docker install)..."
az vm run-command invoke -g $ResourceGroup -n $VmName --command-id RunShellScript `
    --scripts "cloud-init status --wait" -o none

# ship the source (no git remote needed)
$tar = Join-Path $env:TEMP "openpitch-src.tgz"
tar -czf $tar -C $root --exclude=__pycache__ --exclude=*.egg-info --exclude=.pytest_cache openpitch deploy pyproject.toml README.md Dockerfile
scp -o StrictHostKeyChecking=accept-new $tar "openpitch@${fqdn}:/opt/openpitch/src.tgz"
if ($DbSnapshot) {
    Write-Host "Uploading the database snapshot..."
    scp $DbSnapshot "openpitch@${fqdn}:/opt/openpitch/openpitch.db.gz"
    $seed = "docker volume create deploy_openpitch_data >/dev/null && docker run --rm -v deploy_openpitch_data:/data -v /opt/openpitch:/in python:3.13-slim sh -c 'gunzip -c /in/openpitch.db.gz > /data/openpitch.db' && rm /opt/openpitch/openpitch.db.gz"
    $backfill = "true"      # the snapshot already has the history; the server keeps it current
} else {
    $seed = "true"
    $backfill = "nohup docker compose exec -T openpitch openpitch backfill > /opt/openpitch/backfill.log 2>&1 &"
}

$remote = @"
set -e
cd /opt/openpitch
# Windows (OneDrive) folders arrive read-only in the archive: unpack with writable folders, then fix modes
chmod -R u+rwX openpitch deploy 2>/dev/null || true
tar --no-same-permissions --delay-directory-restore --warning=no-unknown-keyword -xzf src.tgz
chmod -R u+rwX,go+rX openpitch deploy
cd deploy
export OPENPITCH_DOMAIN=$fqdn OPENPITCH_AUTH=$Auth
printf 'OPENPITCH_DOMAIN=%s\nOPENPITCH_AUTH=%s\n' "`$OPENPITCH_DOMAIN" "`$OPENPITCH_AUTH" > .env
$seed
docker compose up -d --build
sleep 10
$backfill
"@
ssh openpitch@$fqdn $remote

Write-Host ""
Write-Host "OpenPitch: https://$fqdn   (docs: https://$fqdn/docs)"
Write-Host "Issue a key:  ssh openpitch@$fqdn 'cd /opt/openpitch/deploy && docker compose exec openpitch openpitch keys create --name ""Name"" --contact email'"
