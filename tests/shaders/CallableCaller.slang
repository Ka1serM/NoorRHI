#include "CallTypes.h"

[shader("raygeneration")]
void callerMain() {
    const CallTypes::Arguments arguments = rootArguments<CallTypes::Arguments>();
    const uint2 pixel = launchIndex().xy;
    CallTypes::Payload payload;
    payload.value = pixel.x;
    payload.row = pixel.y;
    callShader(pixel.x % 2u, payload);
    arguments.result[pixel.y * arguments.width + pixel.x] = payload.value;
}
