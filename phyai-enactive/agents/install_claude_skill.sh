#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
common_source_root="$repo_root/agents/skills"
override_source_root="$repo_root/agents/claude"
source "$repo_root/agents/skill_merges.sh"

usage() {
  cat <<'EOF'
Usage: install_claude_skill.sh [--project|--user] [--claude-home DIR] [SKILL ...]

Install Enactive skill bundles into Claude Code's harness skills directory.

Options:
  --user            Install to user-level skills (default).
                    Target: $CLAUDE_HOME/skills, falls back to ~/.claude/skills.
  --project         Install to project-level skills under <repo>/.claude/skills.
  --claude-home DIR Override CLAUDE_HOME (user-level only).
  -h, --help        Show this help.

If no SKILL names are passed, every directory under agents/skills/ is installed.
If agents/claude/<skill>/ exists, it overrides the shared source for Claude only.
Each source must be a directory containing SKILL.md with proper frontmatter.
EOF
}

mode="user"
claude_home="${CLAUDE_HOME:-$HOME/.claude}"
skills=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)
      mode="project"
      shift
      ;;
    --user)
      mode="user"
      shift
      ;;
    --claude-home)
      claude_home="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        skills+=("$1")
        shift
      done
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      skills+=("$1")
      shift
      ;;
  esac
done

if [[ "$mode" == "project" ]]; then
  skills_root="$repo_root/.claude/skills"
else
  skills_root="$claude_home/skills"
fi

if [[ ${#skills[@]} -eq 0 ]]; then
  mapfile -t skills < <(
    {
      find "$common_source_root" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null || true
      find "$override_source_root" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null || true
    } | sort -u
  )
fi

if [[ ${#skills[@]} -eq 0 ]]; then
  echo "No skills found under $common_source_root" >&2
  exit 1
fi

mkdir -p "$skills_root"

declare -A installed_skills=()
for requested_skill in "${skills[@]}"; do
  if [[ ! "$requested_skill" =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    echo "Invalid skill name: $requested_skill" >&2
    exit 2
  fi
  skill_name="${enactive_skill_merges[$requested_skill]:-$requested_skill}"
  [[ -z "${installed_skills[$skill_name]:-}" ]] || continue
  source_dir="$common_source_root/$skill_name"
  if [[ -d "$override_source_root/$skill_name" ]]; then
    source_dir="$override_source_root/$skill_name"
  fi
  target_dir="$skills_root/$skill_name"

  if [[ ! -f "$source_dir/SKILL.md" ]]; then
    echo "Missing skill source: $source_dir/SKILL.md" >&2
    echo "Available skills:" >&2
    {
      find "$common_source_root" -mindepth 1 -maxdepth 1 -type d -printf '  %f\n' 2>/dev/null || true
      find "$override_source_root" -mindepth 1 -maxdepth 1 -type d -printf '  %f (claude override)\n' 2>/dev/null || true
    } | sort >&2
    exit 1
  fi

  frontmatter_name="$(awk -F': *' '$1 == "name" {print $2; exit}' "$source_dir/SKILL.md")"
  frontmatter_description="$(awk -F': *' '$1 == "description" {sub(/^[[:space:]]*/, "", $2); print $2; exit}' "$source_dir/SKILL.md")"
  if [[ "$(sed -n '1p' "$source_dir/SKILL.md")" != "---" || -z "$frontmatter_name" || -z "$frontmatter_description" || "$frontmatter_name" != "$skill_name" ]]; then
    echo "Invalid SKILL.md frontmatter: $source_dir/SKILL.md" >&2
    exit 1
  fi

  install_skill_copy "$source_dir" "$skills_root"
  installed_skills[$skill_name]=1
  echo "Installed Claude skill: $target_dir"
done

echo
echo "Restart Claude Code or start a new session if the skill list is already loaded."
