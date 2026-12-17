#!/usr/bin/env bash
# Author-only: commit the built site in the gh-pages worktree and push it. NEVER run overnight.
# Usage: site/deploy.sh [--squash] [--no-push]
set -euo pipefail

SQUASH=0; PUSH=1
for a in "$@"; do
  case "$a" in
    --squash) SQUASH=1 ;;
    --no-push) PUSH=0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE_DIR="${SITE_DIR:-$REPO/../conformal-gcs-site}"
SITE_DIR="$(cd "$SITE_DIR" && pwd)"

branch="$(git -C "$SITE_DIR" rev-parse --abbrev-ref HEAD)"
[ "$branch" = "gh-pages" ] || { echo "ERROR: $SITE_DIR is on '$branch', expected gh-pages" >&2; exit 1; }
[ -f "$SITE_DIR/.nojekyll" ] || { echo "ERROR: .nojekyll missing in $SITE_DIR" >&2; exit 1; }

big="$(find "$SITE_DIR" -path "$SITE_DIR/.git" -prune -o -type f -size +51200k -print)"
[ -z "$big" ] || { echo "ERROR: files > 50 MB:"; echo "$big"; exit 1; }
total_kb="$(du -sk --exclude=.git "$SITE_DIR" | cut -f1)"
[ "$total_kb" -le 1048576 ] || { echo "ERROR: site > 1 GB" >&2; exit 1; }
[ "$total_kb" -le 819200 ] || echo "WARNING: site above 800 MB"

sha="$(git -C "$REPO" rev-parse --short HEAD)"
# Untracked files are ignored: only edits to tracked sources make the site non-reproducible.
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  sha="$sha-dirty"
  echo "WARNING: main repo is dirty; the published site is not reproducible from a commit"
fi
echo "Committing as: $(git -C "$SITE_DIR" config user.name) <$(git -C "$SITE_DIR" config user.email)>"

git -C "$SITE_DIR" add -A
if git -C "$SITE_DIR" diff --cached --quiet && [ "$SQUASH" -eq 0 ]; then
  echo "Nothing changed."
  exit 0
fi
git -C "$SITE_DIR" diff --cached --quiet || \
  git -C "$SITE_DIR" commit -m "Site build from main@$sha ($(date -I))"

if [ "$SQUASH" -eq 1 ]; then
  if [ "$(git -C "$SITE_DIR" rev-list --count HEAD)" -eq 1 ]; then
    echo "Branch already has exactly one commit; skipping squash."
  else
    new="$(git -C "$SITE_DIR" commit-tree 'HEAD^{tree}' -m "Site build from main@$sha ($(date -I)) [squashed]")"
    git -C "$SITE_DIR" reset --soft "$new"
  fi
fi

if [ "$PUSH" -eq 1 ]; then
  # Pushing is irreversible and public: always ask (unless DEPLOY_YES=1).
  if [ "${DEPLOY_YES:-0}" != "1" ]; then
    read -r -p "Push gh-pages to origin? [y/N] " ans
    [ "$ans" = "y" ] || { echo "Not pushed."; exit 0; }
  fi
  if [ "$SQUASH" -eq 1 ]; then
    # Lease against the remote sha we KNOW (taken before any fetch); a fetch first would defeat the lease.
    expected="$(git -C "$SITE_DIR" rev-parse --verify -q refs/remotes/origin/gh-pages || true)"
    if [ -n "$expected" ]; then
      git -C "$SITE_DIR" push --force-with-lease="gh-pages:$expected" origin gh-pages
    else
      git -C "$SITE_DIR" push origin gh-pages   # first deploy: nothing to overwrite
    fi
  else
    git -C "$SITE_DIR" push origin gh-pages
  fi
fi
