// TernaryOperations.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include "assert.h"

// ternary operations to accelerate neural net operations
// https://en.wikipedia.org/wiki/1.58-bit_large_language_model
// instead of having a single ternary variable, the variables are
// spread across two integers, one having the value bit, the value being 0 or 1 for each variable in the various bit positions.
// The advantage of this approach is a bitwise AND operation functions as a single-bit multiplication (see George Boole)
// 
// Values:
// decimal: sign,value
// 1:  01
// 0:  00
// -1: 11
// x: 10 - available for other purposes, e.g. denormal value
// For addition operations the OR operation works for the value bit, the AND operation works for the sign bit
// Addition:
// A   B   X
// 00  00  00
// 01  00  01
// 00  01  01
// 11  00  11
// 00  11  11
// 11  11  10 - denormal value
// 11  01  00
// 01  11  00
// 01  01  10 - denormal value
// 
// For multplication the sign bit is handled with a XOR operation, and the value bit is handled with the AND operation
// 
// Multiplication:
// A   B   X
// 00  00  00
// 01  00  00
// 10  00  disallowed
// 11  00  00
// 00  01  00
// 01  01  01
// 10  01  disallowed
// 11  01  11
// 00  10  disallowed
// 01  10  disallowed
// 10  10  disallowed
// 11  10  disallowed
// 00  11  00
// 01  11  11
// 10  11  disallowed
// 11  11  01
//  
// For the accumulation function, usually handled with the multiply-accumulate construct, it is handled with log(N) operations where N is the number of bits
// Let's do an 8-bit example 
// mask1 = 0b01010101
// let x1=11111111
// #the masking operation opens up a bit for each place 
// x2 = (x1 & mask1) + (x1 >> 1) & mask1
// mask2 = 0b00110011
// x3=x2 & mask2 + (x2 >> 2) & mask2
// mask3=0b00001111
// result = x3 & mask3 + (x3>>4)
// 
// We have a sign bit to consider for each value, so the total should consider the sign bit.
// We can mask-off the values prior to tallying the value bits, then subtract the number of negative bits from the number of positive bits.
// Let count_bits be the name of our counting function, and x is the 
// total=count_bits(values & (~signs))-count_bits(values & signs)
//
// For the final step we have the activation function.  Basically if the total is 0, the output is 0, if positive the output is 1, if negative the output is -1
// activation(x) 
//   if x<0: return -1
//   elif x>0: return 1
//   else: return 0
// if effect the activation function is two comparisons.  We could directly test whether the sign bit is non-zero, and 
// whether the whole value is non-zero, the only cost is readability

int count_bits(unsigned v) {
    unsigned m;
    m = 0b01010101010101010101010101010101;
    v = (v & m) + (v >> 1 & m);
    m = 0b00110011001100110011001100110011;
    v = (v & m) + (v >> 2 & m);
    m = 0b00001111000011110000111100001111;
    v = (v & m) + (v >> 4 & m);
    m = 0b00000000111111110000000011111111;
    v = (v & m) + (v >> 8 & m);
    m = 0b00000000000000001111111111111111; //going with 16, nevermind that 32 is a 5-bit value
    v = (v & m) + (v >> 16 & m);
    return v;
}


typedef struct _ternary {
    unsigned v = 0; //value bits
    unsigned s = 0; //sign bits
    _ternary(unsigned values = 0, unsigned signs = 0) :v(values), s(signs) {}

    _ternary add(const _ternary &rhv) {
        _ternary sum = *this;
        sum.v ^= rhv.v ;
        const unsigned c = v & rhv.v;
        sum.s ^= rhv.s ^ c;
        return sum;
    }
    _ternary neg() {
        _ternary nv = *this;
        nv.s = ~nv.s & nv.v; //AND with value bit so we don't negate 0
        return nv;
    }
    _ternary mul(const _ternary& rhv) {
        _ternary p;
        p.v = v & rhv.v;
        p.s = (s ^ rhv.s) & p.v; //AND with value bit so we don't negate 0
        return p;
    }
    int acc() const { //accumulate signed bits (-1)+(0)+(1)==0
        int sum = count_bits(v & (~s)) - count_bits(v & s);
        return sum;
    }
    bool operator ==(const _ternary& rhv) const {
        return (v == rhv.v) && (s == rhv.s);
    }
} ternary;

int activation_f(const ternary& v) {
    int l=v.acc();
    if (l & 0x80000000) { //is negative? return -1
        return -1;
    } 
    if (l) {
        return 1;
    }
    return 0;
}

unsigned bits[] = { 0x00000001,0x00000002,0x00000004,0x00000008,0x00000010,0x00000020,0x00000040,0x00000080,
    0x00000100,0x00000200,0x00000400,0x00000800,0x00001000,0x00002000,0x00004000,0x00008000,
    0x00010000,0x00020000,0x00040000,0x00080000,0x00100000,0x00200000,0x00400000,0x00800000,
    0x01000000,0x02000000,0x04000000,0x08000000,0x10000000,0x20000000,0x40000000,0x80000000 };

void test_count_bits() {
    assert(0 == count_bits(0x00000000));
    assert(32 == count_bits(0xFFFFFFFF));
    assert(1 == count_bits(bits[0]));
    assert(1 == count_bits(bits[1]));
    assert(1 == count_bits(bits[2]));
    assert(1 == count_bits(bits[4]));
    assert(1 == count_bits(bits[8]));
    assert(1 == count_bits(bits[16]));
    assert(2 == count_bits(bits[1] | bits[2]));
    assert(2 == count_bits(bits[2] | bits[4]));
    assert(2 == count_bits(bits[4] | bits[8]));
    assert(2 == count_bits(bits[8] | bits[16]));
    assert(3 == count_bits(bits[0] | bits[2] | bits[3]));
    assert(3 == count_bits(bits[1] | bits[4] | bits[6]));
    assert(3 == count_bits(bits[2] | bits[6] | bits[9]));
    assert(3 == count_bits(bits[3] | bits[8] | bits[12]));
    assert(3 == count_bits(bits[4] | bits[10] | bits[15]));
    assert(3 == count_bits(bits[5] | bits[12] | bits[18]));
    assert(3 == count_bits(bits[6] | bits[14] | bits[21]));
    assert(3 == count_bits(bits[7] | bits[16] | bits[24]));
    assert(3 == count_bits(bits[8] | bits[18] | bits[27]));
    assert(3 == count_bits(bits[9] | bits[20] | bits[30]));
    assert(4 == count_bits(bits[0] | bits[1] | bits[2] | bits[3]));
    assert(4 == count_bits(bits[1] | bits[3] | bits[5] | bits[7]));
    assert(4 == count_bits(bits[2] | bits[4] | bits[6] | bits[8]));
    assert(4 == count_bits(bits[3] | bits[6] | bits[9] | bits[12]));
    assert(4 == count_bits(bits[4] | bits[8] | bits[12] | bits[16]));
    assert(4 == count_bits(bits[5] | bits[10] | bits[15] | bits[20]));
    assert(4 == count_bits(bits[6] | bits[12] | bits[18] | bits[24]));
    assert(4 == count_bits(bits[7] | bits[14] | bits[21] | bits[28]));
    assert(5 == count_bits(bits[0] | bits[1] | bits[2] | bits[3] | bits[4]));
    assert(5 == count_bits(bits[1] | bits[2] | bits[4] | bits[8] | bits[16]));
}

void test_add() {
    // Addition:
// A   B   X
// 00  00  00
// 01  00  01
// 00  01  01
// 11  00  11
// 00  11  11
// 11  11  10 - denormal value
// 11  01  00
// 01  11  00
// 01  01  10 - denormal value


    //test add
    {
        ternary sum(0), t1(0), t2(0);
        assert(sum == t1.add(t2));
    }

    {
        ternary sum(1), t1(0), t2(1);
        assert(sum == t1.add(t2));
    }

    {
        ternary sum(1), t1(1), t2(0);
        assert(sum == t1.add(t2));
    }

    {
        ternary sum(1, 1), t1(1, 1), t2(0);
        assert(sum == t1.add(t2));
    }

    {
        ternary sum(1, 1), t1(0, 0), t2(1, 1);
        assert(sum == t1.add(t2));
    }

    {
        ternary sum(0, 0), t1(1, 1), t2(1, 0);
        const auto ts = t1.add(t2);
        assert(sum == t1.add(t2));
    }

    {
        ternary sum(0, 0), t1(1, 0), t2(1, 1);
        assert(sum == t1.add(t2));
    }

    { //denorm
        ternary sum(0, 1), t1(1, 0), t2(1, 0);
        assert(sum == t1.add(t2));
    }

    { //denorm
        ternary sum(0, 1), t1(1, 1), t2(1, 1);
        assert(sum == t1.add(t2));
    }

    { 
        ternary sum(0x88888888, 0xF89ABCDE), t1(0x01234567, 0xFEDCBA98), t2(0x89ABCDEF, 0x7654321);
        assert(sum == t1.add(t2));
        assert(t1.add(t2) == t2.add(t1)); //test commutation
    }

}

void test_mul() {
    {
        ternary x(0x00000000, 0x00000000), a(0x00000000, 0x00000000), b(0x00000000, 0x00000000);
        assert(x == a.mul(b));
    }

    {
        ternary x(0x00000000, 0x00000000), a(0xFFFFFFFF, 0x00000000), b(0x00000000, 0x00000000);
        assert(x == a.mul(b));
        assert(x == b.mul(a));
    }

    {
        ternary x(0xFFFFFFFF, 0x00000000), a(0xFFFFFFFF, 0x00000000), b(0xFFFFFFFF, 0x00000000);
        assert(x == a.mul(b));
        assert(x == b.mul(a));
    }

    {
        ternary x(0xFFFFFFFF, 0xFFFFFFFF), a(0xFFFFFFFF, 0xFFFFFFFF), b(0xFFFFFFFF, 0x00000000);
        assert(x == a.mul(b));
        assert(x == b.mul(a));
    }

    {
        ternary x(0xFFFFFFFF, 0x00000000), a(0xFFFFFFFF, 0xFFFFFFFF), b(0xFFFFFFFF, 0xFFFFFFFF);
        assert(x == a.mul(b));
        assert(x == b.mul(a));
    }
}

void test_acc() {
    {
        ternary x(0x0);
        assert(x.acc() == 0);
    }

    {
        ternary x(0x12345678);
        assert(x.acc() == 13);
    }

    {
        ternary x(0x12345678, 0xFFFFFFFF);
        assert(x.acc() == -13);
    }

    {
        ternary x(0x12345678, 0xFFFF0000);
        assert(x.acc() == 3);
    }

    {
        ternary x(0x12345678, 0x0000FFFF);
        assert(x.acc() == -3);
    }
}

//test the activation function
void test_actif() {
    {
        ternary x(0x0);
        assert(activation_f(x) == 0);
    }

    {
        ternary x(0x12345678);
        assert(activation_f(x) == 1);
    }

    {
        ternary x(0x12345678, 0xFFFFFFFF);
        assert(activation_f(x) == -1);
    }

    {
        ternary x(0x12345678, 0xFFFF0000);
        assert(activation_f(x) == 1);
    }

    {
        ternary x(0x12345678, 0x0000FFFF);
        assert(activation_f(x) == -1);
    }
}

int main()
{
    assert(sizeof(unsigned) == 4);
    test_count_bits();
    test_add();
    test_mul();
    test_acc();
    test_actif();
}

