//go:generate bash -c "rm -f CH06_SEC05_1_DeepCNN*.png"
//go:generate gd -o CH06_SEC05_1_DeepCNN.md CH06_SEC05_1_DeepCNN.go

package main

import (
	"bufio"
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/kortschak/gd/show"
	drawimg "golang.org/x/image/draw"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	rnd := rand.New(rand.NewSource(1))

	xTrain, tTrain := readLetters("../DATA/lettersTrainSet.mat", "XTrain", "TTrain_cell")
	xTest, tTest := readLetters("../DATA/lettersTestSet.mat", "XTest", "TTest_cell")

	var plots []*plot.Plot
	for _, i := range rnd.Perm(len(tTrain))[:20] {
		plots = append(plots, grayMap(mat.NewDense(side, side, xTrain.RawRowView(i))))
	}
	img := vgimg.New(15*vg.Centimeter, 12*vg.Centimeter)
	drawTiles(draw.New(img), 5, plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide neural networks, so the layers of this one and their
	gradients are in the helper code below, where most of the work is done by matrix
	multiplication. The layers and the training are the same as in the Python code,
	including the settings that Keras uses by default:

	- a convolution with 16 filters of 5×5 pixels, keeping only positive values;
	- the maximum of each 2×2 square of the filtered images;
	- a dense layer with an output for each letter, which are made into
	  probabilities by the softmax function.

	The weights are found by stochastic gradient descent with momentum, using 32
	images for each step. The loss is the mean over the training images of the cross
	entropy, found as the network is trained.
	*/

	const (
		filters  = 16
		classes  = 3
		epochs   = 30
		batch    = 32
		rate     = 0.01
		momentum = 0.9
	)
	net := newNetwork(rnd, filters, classes)
	losses := net.train(rnd, xTrain, tTrain, epochs, batch, rate, momentum)
	// Print the losses together so that they are shown as a single block of output.
	var progress strings.Builder
	for i, loss := range losses {
		fmt.Fprintf(&progress, "Epoch %d/%d - loss: %.4f\n", i+1, epochs, loss)
	}
	fmt.Print(progress.String())

	yPredict := net.predict(xTest)
	var correct int
	for i, y := range yPredict {
		if y == tTest[i] {
			correct++
		}
	}
	fmt.Printf("Accuracy = %.4f\n", float64(correct)/float64(len(tTest)))
}

/*{md}
The code below is helper code only.
*/

const (
	side     = 28                // Width and height of the images.
	kernel   = 5                 // Width and height of the filters.
	filtered = side - kernel + 1 // Width and height of the filtered images.
	pooled   = filtered / 2      // Width and height after taking the maximum of each square.
)

// readLetters returns the images and labels in the named variables of the
// MAT-file at path. Each row of x is an image, with the rows of its pixels one
// after another. The labels are zero for A, one for B, and so on.
func readLetters(path, images, labels string) (x *mat.Dense, class []int) {
	const (
		miDOUBLE = 9
		miMATRIX = 14
	)
	path = filepath.FromSlash(path)

	dims, r := readMAT(path, images)
	typ, data := readElement(r)
	if typ != miDOUBLE || len(dims) != 4 || dims[0] != side || dims[1] != side || dims[2] != 1 {
		log.Fatalf("%s does not hold grayscale images of %d×%[2]d pixels", images, side)
	}
	x = mat.NewDense(dims[3], side*side, nil)
	x.Apply(func(i, j int, _ float64) float64 {
		row, col := j/side, j%side
		at := i*side*side + col*side + row // The elements are column-major.
		return math.Float64frombits(binary.LittleEndian.Uint64(data[8*at:]))
	}, x)

	dims, r = readMAT(path, labels)
	if dims[0] != x.RawMatrix().Rows {
		log.Fatalf("%s does not have a label for each image", labels)
	}
	class = make([]int, dims[0])
	for i := range class {
		// Each cell is a matrix of characters.
		typ, data := readElement(r)
		if typ != miMATRIX {
			log.Fatalf("%s is not a cell array", labels)
		}
		cell := bytes.NewReader(data)
		for range 3 {
			readElement(cell) // Array flags, dimensions and name.
		}
		_, letter := readElement(cell)
		class[i] = int(letter[0] - 'A')
	}
	return x, class
}

// readMAT returns the dimensions of the named array in the MATLAB 5 MAT-file at
// path, and a reader for the elements that hold its contents.
func readMAT(path, name string) (dims []int, contents io.Reader) {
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
		_, size := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			for ; len(size) != 0; size = size[4:] {
				dims = append(dims, int(binary.LittleEndian.Uint32(size)))
			}
			data, err := io.ReadAll(elem)
			if err != nil {
				log.Fatal(err)
			}
			return dims, bytes.NewReader(data)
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

// grayMap returns a plot of the elements of a with the first row at the top. The
// smallest is black and the largest is white.
func grayMap(a mat.Matrix) *plot.Plot {
	lo, hi := mat.Min(a), mat.Max(a)
	r, c := a.Dims()
	img := image.NewGray(image.Rect(0, 0, c, r))
	for i := range r {
		for j := range c {
			img.SetGray(j, i, color.Gray{Y: uint8(255 * (a.At(i, j) - lo) / (hi - lo))})
		}
	}
	p := plot.New()
	p.HideAxes()
	// Enlarge the image first, since pixels are blurred when it is drawn.
	p.Add(plotter.NewImage(scaled(img, 640), 0, 0, float64(c), float64(r)))
	return p
}

func scaled(img image.Image, max int) image.Image {
	rect := img.Bounds()
	dx, dy := rect.Dx(), rect.Dy()
	switch {
	case dx < dy:
		dx, dy = dx*max/dy, max
	case dy < dx:
		dx, dy = max, dy*max/dx
	default:
		dx, dy = max, max
	}
	scaled := image.NewRGBA(image.Rect(0, 0, dx, dy))
	drawimg.NearestNeighbor.Scale(scaled, scaled.Bounds(), img, rect, drawimg.Over, nil)
	return scaled
}

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}

// network is a convolution layer followed by a dense layer. There is a column of
// conv for each filter, and of dense for each class. Their last rows are the
// biases, which are added to the outputs.
type network struct {
	conv, dense *mat.Dense
}

// newNetwork returns a network with biases of zero and random weights. Their range
// is that of the Glorot uniform initializer, which is the default in Keras.
func newNetwork(rnd *rand.Rand, filters, classes int) *network {
	random := func(in, out, fanIn, fanOut int) *mat.Dense {
		limit := math.Sqrt(6 / float64(fanIn+fanOut))
		w := mat.NewDense(in+1, out, nil)
		for i := range in {
			for j := range out {
				w.Set(i, j, limit*(2*rnd.Float64()-1))
			}
		}
		return w
	}
	const area = kernel * kernel
	features := pooled * pooled * filters
	return &network{
		conv:  random(area, filters, area, area*filters),
		dense: random(features, classes, features, classes),
	}
}

// train fits the network to the images in the rows of x and their classes by
// stochastic gradient descent, changing its weights in place, and returns the mean loss during each epoch.
func (n *network) train(rnd *rand.Rand, x *mat.Dense, class []int, epochs, batch int, rate, momentum float64) []float64 {
	var vConv, vDense mat.Dense
	vConv.CloneFrom(n.conv)
	vConv.Zero()
	vDense.CloneFrom(n.dense)
	vDense.Zero()
	step := func(w, v, grad *mat.Dense) {
		v.Scale(momentum, v)
		grad.Scale(rate, grad)
		v.Sub(v, grad)
		w.Add(w, v)
	}

	losses := make([]float64, epochs)
	for i := range losses {
		for idx := range slices.Chunk(rnd.Perm(len(class)), batch) {
			images := mat.NewDense(len(idx), side*side, nil)
			want := make([]int, len(idx))
			for j, k := range idx {
				images.SetRow(j, x.RawRowView(k))
				want[j] = class[k]
			}
			loss, gradConv, gradDense := n.gradient(images, want)
			losses[i] += loss * float64(len(idx)) / float64(len(class))
			step(n.conv, &vConv, gradConv)
			step(n.dense, &vDense, gradDense)
		}
	}
	return losses
}

// gradient returns the mean cross entropy for the images in the rows of x, and
// its derivatives with respect to the elements of n.
func (n *network) gradient(x *mat.Dense, class []int) (loss float64, conv, dense *mat.Dense) {
	a := n.forward(x)
	rows, _ := x.Dims()

	// The derivatives with respect to the outputs of the dense layer.
	var dOut mat.Dense
	dOut.Apply(func(i, j int, logP float64) float64 {
		p := math.Exp(logP)
		if j == class[i] {
			loss -= logP / float64(rows)
			p--
		}
		return p / float64(rows)
	}, a.logProb)

	dense = new(mat.Dense)
	dense.Mul(a.features.T(), &dOut)

	// Only the largest element in each square, if it is positive, has an effect
	// on the output.
	var dFeatures mat.Dense
	dFeatures.Mul(&dOut, n.dense.T())
	patches, _ := a.patches.Dims()
	_, filters := n.conv.Dims()
	dFiltered := mat.NewDense(patches, filters, nil)
	for i, from := range a.from {
		features, d := a.features.RawRowView(i), dFeatures.RawRowView(i)
		for j, r := range from {
			if features[j] > 0 {
				dFiltered.Set(r, j%filters, d[j])
			}
		}
	}
	conv = new(mat.Dense)
	conv.Mul(a.patches.T(), dFiltered)
	return loss, conv, dense
}

// activations holds the values found on the way through a network.
type activations struct {
	patches  *mat.Dense // The part of an image under a filter, for each position in each image.
	features *mat.Dense // The inputs to the dense layer, with a row for each image.
	from     [][]int    // The row of patches that gave each feature that is not zero.
	logProb  *mat.Dense // The logarithms of the probabilities, with a row for each image.
}

// forward returns the activations for the images in the rows of x.
func (n *network) forward(x *mat.Dense) activations {
	rows, _ := x.Dims()
	_, filters := n.conv.Dims()

	under := patches(x)
	var filteredImages mat.Dense
	filteredImages.Mul(under, n.conv)

	cells := pooled * pooled
	features := mat.NewDense(rows, cells*filters+1, nil)
	from := make([][]int, rows)
	for i := range from {
		from[i] = make([]int, cells*filters)
		row := features.RawRowView(i)
		row[cells*filters] = 1 // The bias.
		for cell := range cells {
			corner := i*filtered*filtered + 2*(cell/pooled)*filtered + 2*(cell%pooled)
			largest := row[cell*filters : (cell+1)*filters] // Starts as zero, so negative values are ignored.
			for _, r := range []int{corner, corner + 1, corner + filtered, corner + filtered + 1} {
				for f, v := range filteredImages.RawRowView(r) {
					if v > largest[f] {
						largest[f] = v
						from[i][cell*filters+f] = r
					}
				}
			}
		}
	}

	// The softmax function.
	var logProb mat.Dense
	logProb.Mul(features, n.dense)
	for i := range rows {
		out := logProb.RawRowView(i)
		floats.AddConst(-floats.LogSumExp(out), out)
	}
	return activations{patches: under, features: features, from: from, logProb: &logProb}
}

// patches returns a matrix with a row holding the pixels under a filter for each
// of its positions in each of the images in the rows of x. The last column is
// ones, which are multiplied by the bias. The convolution of the images with a
// set of filters is then a matrix multiplication.
func patches(x *mat.Dense) *mat.Dense {
	rows, _ := x.Dims()
	dst := mat.NewDense(rows*filtered*filtered, kernel*kernel+1, nil)
	for i := range rows {
		pixels := x.RawRowView(i)
		for r := range filtered {
			for c := range filtered {
				patch := dst.RawRowView((i*filtered+r)*filtered + c)
				for k := range kernel {
					copy(patch[k*kernel:(k+1)*kernel], pixels[(r+k)*side+c:])
				}
				patch[kernel*kernel] = 1
			}
		}
	}
	return dst
}

// predict returns the most probable class of each of the images in the rows of x.
func (n *network) predict(x *mat.Dense) []int {
	rows, cols := x.Dims()
	class := make([]int, rows)
	for i := range class {
		a := n.forward(x.Slice(i, i+1, 0, cols).(*mat.Dense))
		class[i] = floats.MaxIdx(a.logProb.RawRowView(0))
	}
	return class
}
