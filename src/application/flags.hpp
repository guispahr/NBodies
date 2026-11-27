#ifndef FLAGS_HPP
#define FLAGS_HPP

// enum InitTypes
// {
//     Empty,
//     GrayScott,
//     MultipleSpots,
//     Random,
//     RandomBlobs,
//     Grid,
//     Rings,
//     Stripes
// };

struct Flags
{
    bool reset = false;
    bool switchBackend = false;
    bool updateParticles = false;
    // InitTypes type = InitTypes::GrayScott;
};

#endif
