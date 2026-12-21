import os
import getopt
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)




def read_manifest(path):
    manifest = []
    with open(path, "r") as f:
        for line in f:
            manifest.append(line)
    return manifest


def _write_manifest(manifest_path, manifest):
    with open(manifest_path, "w") as f:
        for m in manifest:
            f.write(m)
    return


def make_line(number, panel, description, figure_paths, is_SI):
    figure_paths = " | ".join(figure_paths)
    if is_SI:
        return f"Figure_S{number} {panel}: {description} -> {figure_paths}\n"
    else:
        return f"Figure_{number} {panel}: {description} -> {figure_paths}\n"


def replace_line(manifest_path, manifest, line_number, line):
    manifest[line_number] = line
    _write_manifest(manifest_path, manifest)
    return 


def add_line(manifest_path, manifest, line_number, line):
    manifest.insert(line_number, line)
    _write_manifest(manifest_path, manifest)
    return


def parse_manifest_line(line):
    if not line.startswith("Figure_"):
        return None, None
    components = line.split(" ")
    figure = components[0]
    number = get_fig_number(figure)
    panel = components[1].replace(":", "")
    return number, panel


def parse_figure_number(string):
    start = string.find("Figure") + len("Figure")
    format_err = (
            f"expected format Figure_[NUMBER] or "
            f"Figure_S[NUMBER], got '{string}'"
        )
    if string[start] != "_":
        raise ValueError(format_err)
    num_start = start + 1
    if string[num_start] != "S" and not string[num_start].isnumeric():
        raise ValueError(format_err)
    if string[num_start] == "S":
        num = string[num_start + 1:]
    elif string[num_start].isnumeric():
        num = string[num_start:]
    if not num.isnumeric():
        raise ValueError(format_err)
    return int(num) 


def get_fig_number(num):
    if isinstance(num, str) and num.startswith("Figure_"):
        num = parse_figure_number(num)
        return num
    elif isinstance(num, str) and num.startswith("S"):
        num = int(num[1:])
        return num
    elif isinstance(num, str):
        num = int(num)
        return num
    elif isinstance(num, int):
        return num
    else:
        type_ = type(num)
        raise TypeError("num is of type '{type_}', expected int or str")


def later_fig(numA, panA, numB, panB, allow_same=False):
    numA = get_fig_number(numA)
    numB = get_fig_number(numB)
    if numA > numB:
        return True
    elif numA < numB:
        return False
    if ord(panA.lower()) > ord(panB.lower()):
        return True
    elif ord(panA.lower()) < ord(panB.lower()):
        return False
    if not allow_same:
        raise ValueError("figA and figB are the same figure!")
    return False


def search_line_number(manifest, number, panel):
    line_number = 0
    for i, line in enumerate(manifest):
        curr_number, curr_panel = parse_manifest_line(line)
        try:
            if curr_number is not None and curr_panel is not None:
                if later_fig(number, panel, curr_number, curr_panel):
                    line_number = i + 1
        except TypeError as e:
            raise e
    return line_number


def index_manifest(manifest):
    index = {}
    for i, line in enumerate(manifest):
        figure, panel = parse_manifest_line(line)
        if figure is not None and panel is not None:
            index[(figure, panel)] = i
    return index
    
            
def write_manifest(
        manifest_path,
        number,
        panel,
        description,
        figure_paths,
        debug=False,
    ):
    if "S" in number:
        is_SI = True
        s = "S"
    else:
        is_SI = False
        s = ""
    number = get_fig_number(number)
    manifest = read_manifest(manifest_path)
    index = index_manifest(manifest)
    line = make_line(
        number,
        panel,
        description,
        figure_paths,
        is_SI
    )
    if (number, panel) in index:
        line_number = index[(number, panel)]
        if debug:
            print("REPLACE")
            print("file:", manifest_path)
            print("line:", line_number)
            print("WITH")
            print(repr(line))
            sys.exit(0)
        replace_line(manifest_path, manifest, line_number, line)
        print(
            f"Replaced line in manifest: "
            f"Figure_{s}{number}, {panel} in {manifest_path}"
        )
    else:
        line_number = search_line_number(manifest, number, panel)
        if debug:
            print("ADD")
            print(repr(line))
            print("AT")
            print("file:", manifest_path)
            print("line:", line_number)
            sys.exit(0)
        add_line(manifest_path, manifest, line_number, line)
        print(
            f"Added new line to manifest: "
            f"Figure_{s}{number}, {panel} in {manifest_path}"
        )
    return 


inputs = [
    "figure_number=",
    "figure_panel=",
    "manifest_path=",
    "description=",
    "figure_paths=",
    "debug",
    "help"
]
help_="""
"""
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:],"", inputs)
    opts = dict(opts)
    if "--help" in opts:
        print(help_)
        sys.exit(0)
    debug = "--debug" in opts
    if debug:
        figure_number = "S5"
        figure_panel = "A"
        manifest_path = "/storage/yu/Projects/P000--ESL_continuation/GitHub/ESL_MPRA_2025/_paper_figure_bundles/MANIFEST_SI.txt"
        figure_paths = ["/path/to/figure.pdf"]
        description = "Example description"
    else:
        figure_number = opts["--figure_number"]
        figure_panel = opts["--figure_panel"]
        manifest_path = opts["--manifest_path"]
        figure_paths = opts["--figure_paths"].split(",")
        description = opts["--description"]
    
    write_manifest(
        manifest_path,
        figure_number,
        figure_panel,
        description,
        figure_paths,
        debug=debug,
    )

    logging.info("done")

