#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
codex_home="${CODEX_HOME:-$HOME/.codex}"
common_source_root="$repo_root/agents/skills"
override_source_root="$repo_root/agents/codex"
source "$repo_root/agents/skill_merges.sh"
skills=("$@")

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

mkdir -p "$codex_home/skills"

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
  target_dir="$codex_home/skills/$skill_name"

  if [[ ! -f "$source_dir/SKILL.md" ]]; then
    echo "Missing skill source: $source_dir/SKILL.md" >&2
    echo "Available skills:" >&2
    {
      find "$common_source_root" -mindepth 1 -maxdepth 1 -type d -printf '  %f\n' 2>/dev/null || true
      find "$override_source_root" -mindepth 1 -maxdepth 1 -type d -printf '  %f (codex override)\n' 2>/dev/null || true
    } | sort >&2
    exit 1
  fi

  frontmatter_name="$(awk -F': *' '$1 == "name" {print $2; exit}' "$source_dir/SKILL.md")"
  frontmatter_description="$(awk -F': *' '$1 == "description" {sub(/^[[:space:]]*/, "", $2); print $2; exit}' "$source_dir/SKILL.md")"
  if [[ "$(sed -n '1p' "$source_dir/SKILL.md")" != "---" || -z "$frontmatter_name" || -z "$frontmatter_description" || "$frontmatter_name" != "$skill_name" ]]; then
    echo "Invalid SKILL.md frontmatter: $source_dir/SKILL.md" >&2
    exit 1
  fi

  install_skill_copy "$source_dir" "$codex_home/skills"
  installed_skills[$skill_name]=1
  echo "Installed Codex skill: $target_dir"
done

echo
echo "Restart Codex or start a new session if the skill list is already loaded."
