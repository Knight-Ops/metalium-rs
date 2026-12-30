/* Link script for the images loaded at T2's default reset PC (SoftReset.md:118-123), which need no
 * override: the guarded role runner and the probes, never loaded beside the mover (the role images have
 * their own slots, `tt_isa::l1::roles`). LENGTH stops at the next core's default reset PC (0x12000, NC), for
 * the reason link.x gives. */
MEMORY
{
  L1    (rwx) : ORIGIN = 0x0000E000, LENGTH = 0x4000
  LOCAL (rw)  : ORIGIN = 0xFFB00000, LENGTH = 4K
}

INCLUDE sections.x
