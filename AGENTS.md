# PID filter/tuning project

## Goal

Create a Python tool to analyse blackbox betaflight log (`.bbl`) to help tune filter and PID of fpv drone.
Ultimately I want the tool to give recommandation to have better flight.

## Architecture constraints

- The code should be in python
- Their should be an UI with all the useful curves and analysis tools
- The programm should give recommandation on filter and pid tuning based on the data analysis from .bbl

## Current state

Currently functions have been made to read `.bbl` files and plots curves, keep that and iterate, of course it is possible to modify if it is better to do so.

## Information on the recommandation module

Begin by putting flag for obvious problem (overshoot, oscillations, gyro filter too high,...) and give recommandation on what to modify.
Recommadtion should be automatic responses based on data, for example, if overshoot then recommandation 1 and so on