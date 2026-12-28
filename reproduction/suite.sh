#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
run=reproduction/run.sh
device=${NDR_DEVICE:-cpu}

neural() {
    local id=$1 problem=$2 grid=$3 volume=$4 sigma=$5
    shift 5
    "$run" endr "$id" --prob "problems/$problem.json" --grid "$grid" --v0 "$volume" \
        --device "$device" --sigma "$sigma" --cs 1 "$@"
}

voxel() {
    local id=$1 problem=$2 grid=$3 volume=$4
    shift 4
    "$run" oc "$id" --prob "problems/$problem.json" --grid "$grid" --v0 "$volume" --optim OC "$@"
}

paper_neural() {
    neural "$@" --mgl 0 --iter 5000 --nn 256 --es 1024 --nl 4 --lr 1e-5 \
        --volume-cap "${NDR_VOLUME_CAP:-1500}"
}

case "$1" in
    smoke-oc)
        voxel smoke-mbb-oc 2d/mbb_beam '[24,8]' .3 --mgl 0 --iter 10
        voxel smoke-bridge2d-oc 2d/bridge '[24,12]' .4 --mgl 0 --iter 10
        voxel smoke-roof-oc 2d/roof '[12,12]' .4 --mgl 0 --iter 10
        voxel smoke-bridge3d-oc 3d/bridge '[32,16,8]' .4 --mgl 3 --iter 10
        voxel smoke-cantilever3d-oc 3d/cantilever_flexion '[16,8,8]' .5 --mgl 3 --iter 10
        ;;
    smoke-endr)
        neural smoke-mbb-endr 2d/mbb_beam '[24,8]' .3 6 --mgl 0 --iter 10 --nn 32 --es 64 --lr 1e-5
        neural smoke-bridge2d-endr 2d/bridge '[24,12]' .4 4 --mgl 0 --iter 10 --nn 32 --es 64 --lr 1e-5
        neural smoke-roof-endr 2d/roof '[12,12]' .4 4 --mgl 0 --iter 10 --nn 32 --es 64 --lr 1e-5
        neural smoke-bridge3d-endr-s1 3d/bridge '[32,16,8]' .4 1 --mgl 3 --iter 10 --nn 32 --es 64
        neural smoke-bridge3d-endr-s2p5 3d/bridge '[32,16,8]' .4 2.5 --mgl 3 --iter 10 --nn 32 --es 64
        neural smoke-cantilever3d-endr 3d/cantilever_flexion '[16,8,8]' .5 4 --mgl 3 --iter 10 --nn 32 --es 64
        ;;
    figure2)
        for sigma in 2 4 5 6 7 9 13; do
            paper_neural "mbb-90x30-s$sigma" 2d/mbb_beam '[90,30]' .3 "$sigma"
        done
        ;;
    figure2-paper)
        for sigma in 2 4 5 6 7 13; do
            run_id="mbb-300x100-s$sigma"
            if grep -q 'Exit status: 0' "reproduction/runs/$run_id.log" 2>/dev/null; then
                continue
            fi
            NDR_VOLUME_CAP=1500 paper_neural "$run_id" 2d/mbb_beam '[300,100]' .3 "$sigma"
        done
        ;;
    figure5-source)
        shift
        if [[ $# -eq 0 ]]; then
            set -- 2 4 6 7 9
        fi
        for sigma in "$@"; do
            paper_neural "mbb-300x100-s$sigma" 2d/mbb_beam '[300,100]' .3 "$sigma"
        done
        ;;
    figure3)
        for radius in 0 1 2 3 4; do
            voxel "mbb-120x40-r$radius" 2d/mbb_beam '[120,40]' .3 --mgl 0 --iter 1500 --radius "$radius"
        done
        for nx in 30 60 90 150; do
            ny=$((nx / 3))
            voxel "mbb-${nx}x${ny}-r1" 2d/mbb_beam "[$nx,$ny]" .3 --mgl 0 --iter 1500 --radius 1
        done
        ;;
    figure4)
        for nx in 120 150; do
            ny=$((nx / 3))
            for sigma in 2 6; do
                run_id="mbb-${nx}x${ny}-s$sigma"
                if [[ -f "reproduction/runs/$run_id.log" ]] &&
                    grep -q 'Exit status: 0' "reproduction/runs/$run_id.log"; then
                    continue
                fi
                paper_neural "$run_id" 2d/mbb_beam "[$nx,$ny]" .3 "$sigma"
            done
        done
        ;;
    figure4-paper)
        shift
        if [[ $# -eq 0 ]]; then
            set -- 450 600 750
        fi
        for nx in "$@"; do
            case "$nx" in
                450|600|750) ;;
                *) echo "Figure 4 expects widths 450, 600, or 750" >&2; exit 2 ;;
            esac
        done
        for nx in "$@"; do
            ny=$((nx / 3))
            for sigma in 6 2; do
                run_id="mbb-${nx}x${ny}-s$sigma"
                if grep -q 'Exit status: 0' "reproduction/runs/$run_id.log" 2>/dev/null; then
                    continue
                fi
                NDR_VOLUME_CAP=1500 paper_neural "$run_id" 2d/mbb_beam "[$nx,$ny]" .3 "$sigma"
            done
        done
        ;;
    figure6-oc)
        voxel roof-36x36-r1 2d/roof '[36,36]' .4 --mgl 0 --iter 1500 --radius 1
        voxel bridge-60x30-r1 2d/bridge '[60,30]' .4 --mgl 0 --iter 1500 --radius 1
        ;;
    figure6-endr)
        suffix=
        if [[ ${NDR_VOLUME_CAP:-1500} == paper ]]; then
            suffix=-paper-cap
        fi
        paper_neural "roof-36x36-s4$suffix" 2d/roof '[36,36]' .4 4
        paper_neural "bridge-60x30-s4$suffix" 2d/bridge '[60,30]' .4 4
        ;;
    *)
        echo "Expected smoke-oc, smoke-endr, figure2, figure2-paper, figure3, figure4, figure4-paper, figure5-source, figure6-oc or figure6-endr" >&2
        exit 2
        ;;
esac
