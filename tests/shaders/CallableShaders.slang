#include "CallTypes.h"

//! The row that tripleValue keeps for scaleValue.
static uint scaleRow;

//! The host kernel has no function of this name, so the software link copies it; a call that reads a static faulted the NVIDIA driver in a callable shader.
[noinline]
uint scaleValue(uint value) {
    return value * 3u + 1u + scaleRow * 100u;
}

[shader("callable")]
void tripleValue(inout CallTypes::Payload payload) {
    scaleRow = payload.row;
    payload.value = scaleValue(payload.value);
}

[shader("callable")]
void squareValue(inout CallTypes::Payload payload) {
    payload.value = payload.value * payload.value + payload.row * 1000u;
}
