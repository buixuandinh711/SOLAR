#!/usr/bin/env zsh
set -euo pipefail

BASE_DIR="repo"

# Associative array in zsh
typeset -A repos
repos=(
  openzeppelin-contracts  "OpenZeppelin/openzeppelin-contracts"
  solmate                 "transmissions11/solmate"
  lens-core               "lens-protocol/core"
  useful-solidity-patterns "dragonfly-xyz/useful-solidity-patterns"
  uniswap-v4-core         "Uniswap/v4-core"
  uniswap-v4-periphery    "Uniswap/v4-periphery"
  ctf-exchange           "Polymarket/ctf-exchange"
  thirdweb_contracts           "thirdweb-dev/contracts"
  thirdweb_contracts           "thirdweb-dev/contracts"
)

mkdir -p "$BASE_DIR"

for name repo in "${(@kv)repos}"; do
  echo "Cloning $repo into $BASE_DIR/$name"
  git submodule add --force "https://github.com/$repo.git" "$BASE_DIR/$name"
done
