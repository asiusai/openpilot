# Asius (VamOS) overrides for tools/op.sh, sourced when /ASIUS is present.

function op_venv_dir() {
  if [[ -f "$OPENPILOT_ROOT/.venv/bin/activate" ]]; then
    echo "$OPENPILOT_ROOT/.venv"
  elif [[ -f "/usr/local/venv/bin/activate" ]]; then
    echo "/usr/local/venv"
  fi
}

function op_check_git() {
  echo "Checking for git..."
  if ! command -v "git" > /dev/null 2>&1; then
    echo -e " ↳ [${RED}✗${NC}] git not found on your system!"
    return 1
  else
    echo -e " ↳ [${GREEN}✔${NC}] git found."
  fi

  echo "Checking for LFS client..."
  local lfs_client
  lfs_client="$(git -C "$OPENPILOT_ROOT" rev-parse --path-format=absolute --git-common-dir)/lfs.py"
  if [[ -z "$(git -C "$OPENPILOT_ROOT" ls-files ':(attr:filter=lfs)')" ]]; then
    echo -e " ↳ [${GREEN}✔${NC}] no LFS files in this checkout."
  elif cmp -s "$OPENPILOT_ROOT/lfs.py" "$lfs_client" &&
       [[ "$(git -C "$OPENPILOT_ROOT" config --get filter.lfs.process)" == '"$(git rev-parse --git-common-dir)/lfs.py" filter-process' ]]; then
    echo -e " ↳ [${GREEN}✔${NC}] LFS client installed."
  else
    echo -e " ↳ [${RED}✗${NC}] LFS client missing or outdated! Run 'op setup'"
    return 1
  fi

  echo "Checking for LFS files..."
  local dm_model="$OPENPILOT_ROOT/openpilot/selfdrive/modeld/models/dmonitoring_model.onnx"
  local big_model="$OPENPILOT_ROOT/openpilot/selfdrive/npu/models/big_tinygrad.safetensors"
  if [[ -s "$dm_model" && -r "$dm_model" && -s "$big_model" && -r "$big_model" ]] &&
     ! grep -aq '^version https://git-lfs.github.com/spec/v1$' "$dm_model" &&
     ! grep -aq '^version https://git-lfs.github.com/spec/v1$' "$big_model"; then
    echo -e " ↳ [${GREEN}✔${NC}] LFS files found."
  else
    echo -e " ↳ [${RED}✗${NC}] LFS files not found! Run './tools/lfs.sh pull'"
    return 1
  fi

  echo "Checking for git submodules..."
  for name in $(git config --file .gitmodules --get-regexp path | awk '{ print $2 }' | tr '\n' ' '); do
    if [[ -z $(ls "$OPENPILOT_ROOT/$name") ]]; then
      echo -e " ↳ [${RED}✗${NC}] git submodule $name not found! Run 'git submodule update --init --recursive'"
      return 1
    fi
  done
  echo -e " ↳ [${GREEN}✔${NC}] git submodules found."
}

function op_check_venv() {
  echo "Checking for venv..."
  if [[ -n "$(op_venv_dir)" ]]; then
    echo -e " ↳ [${GREEN}✔${NC}] venv detected."
  else
    echo -e " ↳ [${RED}✗${NC}] Can't activate venv in '$OPENPILOT_ROOT'. Assuming global env!"
  fi
}

function op_activate_venv() {
  local venv_dir
  venv_dir="$(op_venv_dir)"
  # bash 3.2 can't handle this without the 'set +e'
  set +e
  if [[ -n "$venv_dir" ]]; then
    source "$venv_dir/bin/activate" &> /dev/null || true
  fi
  set -e

  export PYTHONPATH="$OPENPILOT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

  # persist venv on PATH across GitHub Actions steps
  if [ -n "$GITHUB_PATH" ] && [ -n "$venv_dir" ]; then
    echo "$venv_dir/bin" >> "$GITHUB_PATH"
  fi
}

function op_venv() {
  op_before_cmd

  local venv_dir
  venv_dir="$(op_venv_dir)"
  if [[ -z "$venv_dir" ]]; then
    echo -e "No venv found in '$OPENPILOT_ROOT'"
    return 1
  fi

  case $SHELL_NAME in
    "zsh")
      ZSHRC_DIR=$(mktemp -d 2>/dev/null || mktemp -d -t 'tmp_zsh')
      echo "source \"$RC_FILE\"; source \"$venv_dir/bin/activate\"" >> "$ZSHRC_DIR/.zshrc"
      ZDOTDIR="$ZSHRC_DIR" zsh ;;
    *)
      bash --rcfile <(echo "source \"$RC_FILE\"; source \"$venv_dir/bin/activate\"") ;;
  esac
}

function op_build() {
  CDIR=$(pwd)
  op_before_cmd
  cd "$CDIR"
  op_run_command python3 -m openpilot.system.manager.build_stamp
}

function op_start() {
  op_run_command sudo sv restart stack
}

function op_stop() {
  op_run_command sudo sv stop stack
}
