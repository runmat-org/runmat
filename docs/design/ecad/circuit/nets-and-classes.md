---
description: Reference for nets in a RunMat circuit. Connect lists and endpoints, net settings (global, power flag, class), buses, interfaces and harnesses, differential pairs, and net classes whose track width and clearance the board's design rules use.
keywords: [nets, connect, net class, power flag, global net, bus, harness, interface, differential pair, track width, clearance]
---
# Nets and net classes

## Connections

`connect [<endpoints>]` joins every endpoint it lists into one net. A `net.<name>` endpoint in the list names the net.

| Endpoint | Names |
|---|---|
| `U1.VIN` | a pin by name |
| `C1."1"` | a pin by number |
| `net.GND`, `net."+3V3"` | a net |
| `port.IN` | a port of the sheet |
| `bus.D.D0` | a member of a bus |
| `harness.USB.DP` | a member of a harness |
| `instance.pwr.VIN` | a port of a placed block |

Every endpoint is a reference. A segment that is not an identifier, such as a pin number or a name with characters outside letters, digits and `_`, is quoted on its own: `C1."1"`, `net."+3V3"`, `U1."A.IN+"`.

In the Desktop, Wire runs from the pin you click to the next pin you click and joins both to one net. Here a status LED's resistor is wired to the LED's anode, and both unconnected-pin markers clear:

<!-- design:clip:ecad/wire -->

## Net settings

A net joins pins. `global = true` joins nets of the same name across every sheet, as power rails and ground do; `power_flag = true` marks a net as driven by a source outside the schematic, such as a connector. A net class carries the rules its nets share:

```circuit fragment
net_class power = { track_width = "0.40 mm", clearance = "0.20 mm" }
net_class analog = { clearance = "0.20 mm" }
interface usb2 = { members = [DP, DN], diff_pairs = [[DP, DN]] }
```

The board reads each class's track width and clearance, and DRC checks them.

In the Desktop, right-click nets and choose Net class to put them in a class (`default` takes them out of theirs). Net class writes the class on each net's `net` statement. When a net has no `net` statement, it adds one to the sheet that draws the net. A net of a repeated sheet is declared once for every channel. A class name the circuit doesn't declare yet is added as `net_class <name> = {}`, ready for its rules.

A `blanket` inside a sheet gives several nets one class and set of parameters:

```circuit fragment
sheet power {
    blanket rails = { nets = [VIN, GND, "+3V3"], class = power, max_length = 50 mm }
}
```

Each listed net takes the class unless its own `net` statement names one; ERC notes each net that keeps a class of its own (`blanket-class-kept`) and warns about a listed net with no pins (`blanket-net-empty`). A name that isn't a net on the sheet is an error. The schematic draws a dashed box round the listed nets' wires, labels and pins, captioned with the blanket's class and parameters.

## Buses, interfaces and harnesses

`bus D = [D0, D1, D2, D3]` groups nets under one name; `bus.D.D2` is one member. An `interface` is a bundle type with named members and differential pairs, and `harness USB = usb2` declares a harness of that type, whose members connect as `harness.USB.DP`.

## Differential pairs

`diff_pair USB = { p = net.DP, n = net.DN }` pairs two nets. The board routes the pair together and checks its gap, its uncoupled length and its skew. See [Board layout](/docs/ecad/layout#design-rules).

## Read next

- [Variants](/docs/ecad/circuit/variants)
- [Rules and checks](/docs/ecad/circuit/rules-and-checks)
