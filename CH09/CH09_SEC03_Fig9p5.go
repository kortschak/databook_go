//go:generate bash -c "rm -f CH09_SEC03_Fig9p5*.png"
//go:generate gd -o CH09_SEC03_Fig9p5.md CH09_SEC03_Fig9p5.go

package main

import (
	"bufio"
	"compress/zlib"
	"encoding/binary"
	"image"
	"image/color"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	path := filepath.FromSlash("../DATA/testSys_Fig9p5_ABCD.mat")
	const miUINT8 = 2 // D is zero, and is stored as a byte.
	_, _, d := readMAT(path, "D", miUINT8)
	sys := system{
		a: readDoubles(path, "A"),
		b: readDoubles(path, "B"),
		c: readDoubles(path, "C"),
		d: mat.NewDense(1, 1, []float64{float64(d[0])}),
	}
	const (
		before = 10 // Steps shown before the start of the input.
		steps  = 100
	)

	/*{md}
	## Figure 1 - simple impulse response

	Each value is held until the next step. The Python code draws the steps the other
	way, so its impulse appears to come before time zero.
	*/

	u := make([]float64, before+steps)
	u[before] = 1
	y := make([]float64, before+steps)
	for i, h := range sys.impulse(steps) {
		y[before+i] = h.At(0, 0)
	}
	show.PNG(stepPlot("u", -before, u), "", "")
	show.PNG(stepPlot("y", -before, y), "", "")

	/*{md}
	## Figure 2 - OKID response

	The Python code stores the random input in an array of integers, which removes the
	fractional parts, so its input only has values such as -1, 0 and 1. That is not done
	here.
	*/

	rnd := rand.New(rand.NewSource(1))
	for i := range 50 {
		u[before+i] = rnd.NormFloat64()
	}
	copy(y[before:], sys.lsim(mat.NewDense(1, steps, u[before:])).RawRowView(0))
	show.PNG(stepPlot("u", -before, u), "", "")
	show.PNG(stepPlot("y", -before, y), "", "")
}

/*{md}
The code below is helper code only.
*/

// system is the discrete-time linear system
//
//	x[k+1] = ax[k] + bu[k]
//	y[k] = cx[k] + du[k]
type system struct {
	a, b, c, d mat.Matrix
}

// impulse returns the response of the system at each step to a unit impulse at step
// zero. Element i, j of each matrix is the response of output i to input j.
func (s system) impulse(steps int) []*mat.Dense {
	y := make([]*mat.Dense, steps)
	y[0] = mat.DenseCopyOf(s.d)
	x := mat.DenseCopyOf(s.b)
	for k := 1; k < steps; k++ {
		y[k] = new(mat.Dense)
		y[k].Mul(s.c, x)
		var next mat.Dense
		next.Mul(s.a, x)
		x = &next
	}
	return y
}

// lsim returns the output of the system, with a column for each column of the input,
// u. The state starts at zero.
func (s system) lsim(u *mat.Dense) *mat.Dense {
	n, _ := s.a.Dims()
	p, _ := s.c.Dims()
	_, steps := u.Dims()
	y := mat.NewDense(p, steps, nil)
	x := mat.NewVecDense(n, nil)
	for k := range steps {
		var cx, du, ax, bu mat.VecDense
		cx.MulVec(s.c, x)
		du.MulVec(s.d, u.ColView(k))
		cx.AddVec(&cx, &du)
		y.SetCol(k, cx.RawVector().Data)

		ax.MulVec(s.a, x)
		bu.MulVec(s.b, u.ColView(k))
		x.AddVec(&ax, &bu)
	}
	return y
}

// readDoubles returns the named matrix of double precision values in the MAT-file
// at path.
func readDoubles(path, name string) *mat.Dense {
	const miDOUBLE = 9
	rows, cols, data := readMAT(path, name, miDOUBLE)
	x := mat.NewDense(rows, cols, nil)
	x.Apply(func(i, j int, _ float64) float64 {
		return math.Float64frombits(binary.LittleEndian.Uint64(data[8*(j*rows+i):]))
	}, x)
	return x
}

// readMAT returns the dimensions and column-major elements of the named matrix
// in the MATLAB 5 MAT-file at path. The elements are the little-endian bytes of
// the values, which must be stored as the given type.
func readMAT(path, name string, typ uint32) (rows, cols int, data []byte) {
	const (
		headerLen    = 128
		miMATRIX     = 14
		miCOMPRESSED = 15
	)

	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	_, err = r.Discard(headerLen)
	if err != nil {
		log.Fatal(err)
	}

	for {
		var tag struct{ Type, Len uint32 }
		err := binary.Read(r, binary.LittleEndian, &tag)
		if err == io.EOF {
			log.Fatalf("no variable %s in %s", name, path)
		}
		if err != nil {
			log.Fatal(err)
		}
		variable := io.LimitReader(r, int64(tag.Len))
		elem := variable
		if tag.Type == miCOMPRESSED {
			elem, err = zlib.NewReader(variable)
			if err != nil {
				log.Fatal(err)
			}
			err = binary.Read(elem, binary.LittleEndian, &tag)
			if err != nil {
				log.Fatal(err)
			}
		}
		if tag.Type != miMATRIX {
			log.Fatalf("unexpected element type %d in %s", tag.Type, path)
		}

		readElement(elem) // Array flags.
		_, dims := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			gotType, data := readElement(elem)
			if gotType != typ || len(dims) != 8 {
				log.Fatalf("%s is not a matrix with element type %d", name, typ)
			}
			rows := int(binary.LittleEndian.Uint32(dims[:4]))
			cols := int(binary.LittleEndian.Uint32(dims[4:]))
			return rows, cols, data
		}

		_, err = io.Copy(io.Discard, variable)
		if err != nil {
			log.Fatal(err)
		}
	}
}

// readElement returns the type and data of the next MAT-file data element.
func readElement(r io.Reader) (typ uint32, data []byte) {
	var tag [8]byte
	_, err := io.ReadFull(r, tag[:])
	if err != nil {
		log.Fatal(err)
	}
	typ = binary.LittleEndian.Uint32(tag[:4])
	if n := typ >> 16; n != 0 {
		// Elements of up to four bytes are held in the tag.
		return typ & 0xffff, tag[4 : 4+n]
	}
	n := int(binary.LittleEndian.Uint32(tag[4:]))
	data = make([]byte, (n+7)/8*8) // Elements are padded to eight bytes.
	_, err = io.ReadFull(r, data)
	if err != nil {
		log.Fatal(err)
	}
	return typ, data[:n]
}

// stepPlot returns an image of the values in y at integer times from start.
func stepPlot(title string, start int, y []float64) image.Image {
	p := plot.New()
	p.Title.Text = title
	p.Add(plotter.NewGrid(), stepLine(start, y, color.Black, 1.5))
	img := vgimg.New(15*vg.Centimeter, 10*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
}

// stepLine returns a line through the values in y at integer times from start, with each
// value held until the next.
func stepLine(start int, y []float64, col color.Color, width vg.Length) *plotter.Line {
	t := make([]float64, len(y))
	for i := range t {
		t[i] = float64(start + i)
	}
	l := line(t, y, col, width)
	l.StepStyle = plotter.PostStep
	return l
}

func line(x, y []float64, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}
