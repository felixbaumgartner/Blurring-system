@echo off
cd /d "%~dp0.."
if not exist output mkdir output
node scripts\serve-dist.mjs 5174 >> output\serve-dist-wrapper.log 2>&1

