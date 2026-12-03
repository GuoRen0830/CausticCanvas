// HTML color inputs and drawing-pad pixels both supply 8-bit sRGB.
export const sRGBToLinear = Float32Array.from({ length: 256 }, (_, byte) => {
  const v = byte / 255
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
})
