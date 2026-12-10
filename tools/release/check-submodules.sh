#!/usr/bin/env bash

while read -r hash submodule ref; do
  if [ "$submodule" = "tinygrad_repo" ]; then
    echo "Skipping $submodule"
    continue
  fi

  branch=master
  if [ "$submodule" = "npu_models_repo" ]; then  # Asius: a repository on Hugging Face
    branch=main
  fi
  git -C "$submodule" fetch --depth 100 origin "$branch"
  git -C "$submodule" branch -r --contains "$hash" | grep "origin/$branch"
  if [ "$?" -eq 0 ]; then
    echo "$submodule ok"
  else
    echo "$submodule: $hash is not on $branch"
    exit 1
  fi
done <<< $(git submodule status --recursive)
