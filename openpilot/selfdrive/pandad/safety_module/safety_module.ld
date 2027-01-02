/* Linker script for standalone loadable opendbc/safety module (safety.bin).
 * Loaded by Core Panda into ITCMRAM at 0x00002000 (56 KB max) with 4 KB isolated RAM at 0x20001000. */

MEMORY
{
  SAFETY_ITCM (rx) : ORIGIN = 0x00002000, LENGTH = 56K
  SAFETY_RAM  (rw) : ORIGIN = 0x20001000, LENGTH = 4K
}

SECTIONS
{
  .safety_header ORIGIN(SAFETY_ITCM) :
  {
    KEEP(*(.safety_header))
    ASSERT(. - ORIGIN(SAFETY_ITCM) == 64, "SafetyModuleHeader must be 64 bytes");
  } >SAFETY_ITCM

  .text :
  {
    . = ALIGN(4);
    *(.text)
    *(.text*)
    . = ALIGN(4);
  } >SAFETY_ITCM

  .rodata :
  {
    . = ALIGN(4);
    *(.rodata)
    *(.rodata*)
    . = ALIGN(4);
  } >SAFETY_ITCM

  .data : AT(ALIGN(LOADADDR(.rodata) + SIZEOF(.rodata), 4))
  {
    . = ALIGN(4);
    _sdata = .;
    *(.data)
    *(.data*)
    . = ALIGN(4);
    _edata = .;
  } >SAFETY_RAM

  _sidata = LOADADDR(.data);

  .bss (NOLOAD) :
  {
    . = ALIGN(4);
    _sbss = .;
    *(.bss)
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    _ebss = .;
  } >SAFETY_RAM

  _safety_image_size = (_sidata + SIZEOF(.data)) - ORIGIN(SAFETY_ITCM);
  _safety_ram_size = _ebss - ORIGIN(SAFETY_RAM);

  ASSERT(_safety_image_size <= LENGTH(SAFETY_ITCM), "safety.bin exceeds 56 KB ITCMRAM limit")
  ASSERT(_safety_ram_size <= LENGTH(SAFETY_RAM), "safety module RAM exceeds 4 KB limit")

  /DISCARD/ :
  {
    *(.ARM.exidx*)
    *(.ARM.extab*)
    *(.eh_frame*)
    *(.comment*)
    *(.note*)
    *(.ARM.attributes*)
  }
}
