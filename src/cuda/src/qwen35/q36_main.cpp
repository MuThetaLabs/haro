// src/qwen35/q36_main.cpp - haro-q36: the Qwen3.6 engine path on its own (the same entry point `haro` switches
// to for a qwen35moe model).
#include "haro/qwen35/engine.hpp"

int main(int argc, char** argv) { return haro::qwen35::run(argc, argv); }
