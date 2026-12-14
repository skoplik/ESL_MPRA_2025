#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/alphagenome_predit.sh.%J.err
#SBATCH --output=bash_outputs/alphagenome_predit.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1



