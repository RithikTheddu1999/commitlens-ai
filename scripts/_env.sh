#!/usr/bin/env sh

load_env_file() {
  env_file="$1"
  if [ ! -f "$env_file" ]; then
    return
  fi

  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      ""|\#*) continue ;;
      *=*) ;;
      *) continue ;;
    esac

    key=${line%%=*}
    value=${line#*=}
    case "$key" in
      *[!A-Za-z0-9_]*|"") continue ;;
    esac

    if eval "[ -z \"\${$key+x}\" ]"; then
      export "$key=$value"
    fi
  done < "$env_file"
}
