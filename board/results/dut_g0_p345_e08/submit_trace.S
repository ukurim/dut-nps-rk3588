// Same non-variadic AArch64 forwarding as front_focus/cache/ioctl_args.S.
.text
.global ioctl
.type ioctl,%function
ioctl:
    movz w3, #0x6441
    movk w3, #0xc068, lsl #16
    cmp x1, x3
    b.eq dut_submit_trace
    mov x3,x2
    mov x2,x1
    mov x1,x0
    mov x0,#29
    b syscall
.size ioctl,.-ioctl
.section .note.GNU-stack,"",%progbits
