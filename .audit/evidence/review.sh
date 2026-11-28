#!/usr/bin/env bash
# usage: review.sh <repo-dir> <pr-number>
# Waits for CI and for Greptile's check run on the PR's head commit, then prints CI status,
# Greptile's verdict on that commit (its check-run summary and the score it writes into the PR
# body) and every comment it added on that commit. Never merges: findings get triaged first.
set -euo pipefail
cd "$1"; pr=$2
repo=$(gh repo view --json nameWithOwner -q .nameWithOwner)
for i in $(seq 1 60); do [ "$(gh pr checks "$pr" 2>/dev/null | grep -c . || true)" -ge 1 ] && break; sleep 10; done
gh pr checks "$pr" --watch --interval 20 >/dev/null 2>&1 || true
echo "== CI"; gh pr checks "$pr" | cut -f1,2
head=$(gh pr view "$pr" --json headRefOid -q .headRefOid)
verdict=""
for i in $(seq 1 80); do
  verdict=$(gh api "repos/$repo/commits/$head/check-runs" -q '.check_runs[] | select(.name=="Greptile Review" and .status=="completed") | .output.summary' | tr '\n' ' ')
  [ -n "$verdict" ] && break; sleep 15
done
echo "== Greptile on ${head:0:7}: ${verdict:-no completed review}"
gh pr view "$pr" --json body -q .body | grep -oE "Confidence Score: [0-9]/5" | tail -1 || true
gh api "repos/$repo/pulls/$pr/comments" -q ".[] | select(.user.login==\"greptile-apps[bot]\" and .original_commit_id==\"$head\") | \"- \(.path):\(.line // .original_line) \(.body | gsub(\"<[^>]*>\"; \"\") | split(\"Prompt To Fix\")[0] | gsub(\"\\n\"; \" \") | .[0:700])\""
