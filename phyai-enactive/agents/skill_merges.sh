declare -A enactive_skill_merges=(
  [enactive-docs-reader]=enactive-docs
  [enactive-docs-organization]=enactive-docs
  [enactive-docs-spacex]=enactive-docs
  [enactive-training-monitor]=enactive-training
  [enactive-training-framework-optimization]=enactive-training
  [enactive-eval-canary]=enactive-eval
  [enactive-eval-artifact-visualizer]=enactive-eval
)

install_skill_copy() (
  local source_dir="$1" skills_root canonical_name previous_name previous_dir backup_root backup_dir="" staging_dir
  skills_root="$(realpath "$2")"
  canonical_name="${source_dir##*/}"
  backup_root="$(dirname "$skills_root")/skill-backups"
  exec 9<"$skills_root"
  flock -x 9

  local target_dir="$skills_root/$canonical_name"
  if [[ ! -d "$target_dir" || -L "$target_dir" ]] || ! diff -qr "$source_dir" "$target_dir" >/dev/null; then
    staging_dir="$(mktemp -d "$(dirname "$skills_root")/.enactive-install.XXXXXXXX")"
    trap 'rm -rf -- "$staging_dir"' EXIT
    cp -R -- "$source_dir" "$staging_dir/$canonical_name"
    if [[ -e "$target_dir" || -L "$target_dir" ]]; then
      mkdir -p "$backup_root"
      backup_dir="$(mktemp -d "$backup_root/$canonical_name.XXXXXXXX")"
      mv -- "$target_dir" "$backup_dir/$canonical_name"
      printf 'Preserved previous skill at %s\n' "$backup_dir/$canonical_name"
    fi
    if ! mv -- "$staging_dir/$canonical_name" "$target_dir"; then
      if [[ -n "$backup_dir" ]]; then mv -- "$backup_dir/$canonical_name" "$target_dir"; fi
      return 1
    fi
  fi

  for previous_name in "${!enactive_skill_merges[@]}"; do
    [[ "${enactive_skill_merges[$previous_name]}" == "$canonical_name" ]] || continue
    previous_dir="$skills_root/$previous_name"
    [[ -e "$previous_dir" || -L "$previous_dir" ]] || continue
    if [[ -z "$backup_dir" ]]; then
      mkdir -p "$backup_root"
      backup_dir="$(mktemp -d "$backup_root/$canonical_name.XXXXXXXX")"
    fi
    mv -- "$previous_dir" "$backup_dir/$previous_name"
    printf 'Preserved previous skill at %s\n' "$backup_dir/$previous_name"
  done
)
