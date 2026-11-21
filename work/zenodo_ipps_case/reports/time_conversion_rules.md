# Time conversion rules

- Internal unit: 0.001 seconds.
- Decimal values are converted with exact Decimal arithmetic and half-up rounding.
- For one-time-per-machine rows, the listed time maps directly to the listed machine.
- For Cartesian machine/tool rows, the source-order rule is machine-major; the shortest listed tool time is retained for the canonical operation-machine matrix.
